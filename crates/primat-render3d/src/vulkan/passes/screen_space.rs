//! Vulkan 1.4 compute screen-space passes: Hi-Z pyramid, GTAO + Contact Shadows, SSR, and Separable SSS.

use primat_gpu::vulkan_sys::vk;
use primat_gpu::{FrameTransaction, GpuError, TextureId, VulkanGpu};

use crate::abi::{HiZParams, SssSeparableParams};
use crate::environment::EnvironmentAssets;
use crate::plan::FramePlan3d;
use crate::targets::ViewGpuTargets;
use crate::vulkan::descriptors::VulkanDescriptors;
use crate::vulkan::passes::{ViewTransientBuffers, ceil_div_u32, mark_tx_texture, w_buf, w_img};
use crate::vulkan::pipeline::VulkanPipelines;
use crate::vulkan::timing::{
    ActiveTimestampRecorder, TS_GTAO_END, TS_GTAO_START, TS_SSR_END, TS_SSR_START,
};

pub fn encode_hiz_pyramid(
    gpu: &mut VulkanGpu,
    tx: &FrameTransaction,
    pipelines: &VulkanPipelines,
    desc: &mut VulkanDescriptors,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
) -> Result<(), GpuError> {
    let (Some(gbuf), Some(hiz)) = (targets.aux_gbuf.as_ref(), targets.hiz.as_ref()) else {
        return Ok(());
    };
    let slot = tx.slot();
    let cmd = tx.command_buffer();

    gpu.transition_image(
        cmd,
        gbuf.aux_depth,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;
    gpu.transition_image_subresource(cmd, hiz.tex, 0, 1, 0, 1, vk::ImageLayout::GENERAL)?;

    let depth_view = gpu.vk_image_info(gbuf.aux_depth)?.default_view;
    let mip0_view = gpu.create_texture_mip_view(hiz.tex, 0, 0)?;

    // Init mip 0
    {
        let set = desc.allocate(slot, desc.hiz_set_layout)?;
        let i0 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: depth_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];
        let i1 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: mip0_view,
            image_layout: vk::ImageLayout::GENERAL,
        }];
        let writes = [
            w_img(set, 0, vk::DescriptorType::SAMPLED_IMAGE, &i0),
            w_img(set, 1, vk::DescriptorType::STORAGE_IMAGE, &i1),
        ];
        let dev = gpu.vk_device();
        unsafe {
            dev.update_descriptor_sets(&writes, &[]);
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines.cs_hiz_init);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                desc.hiz_pipeline_layout,
                0,
                &[set],
                &[],
            );
            dev.cmd_dispatch(
                cmd,
                ceil_div_u32(plan.internal_extent.width, 8),
                ceil_div_u32(plan.internal_extent.height, 8),
                1,
            );
        }
    }

    let mut src_w = plan.internal_extent.width;
    let mut src_h = plan.internal_extent.height;
    let mut prev_view = mip0_view;
    for lvl in 1..hiz.mip_levels {
        let dst_w = (src_w >> 1).max(1);
        let dst_h = (src_h >> 1).max(1);
        gpu.transition_image_subresource(
            cmd,
            hiz.tex,
            lvl - 1,
            1,
            0,
            1,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )?;
        gpu.transition_image_subresource(cmd, hiz.tex, lvl, 1, 0, 1, vk::ImageLayout::GENERAL)?;

        let dst_view = gpu.create_texture_mip_view(hiz.tex, lvl, 0)?;
        let params = HiZParams {
            src_dst_dims: [src_w, src_h, dst_w, dst_h],
        };
        let set = desc.allocate(slot, desc.hiz_set_layout)?;
        let i0 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: prev_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];
        let i1 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: dst_view,
            image_layout: vk::ImageLayout::GENERAL,
        }];
        let writes = [
            w_img(set, 0, vk::DescriptorType::SAMPLED_IMAGE, &i0),
            w_img(set, 1, vk::DescriptorType::STORAGE_IMAGE, &i1),
        ];
        let dev = gpu.vk_device();
        unsafe {
            dev.update_descriptor_sets(&writes, &[]);
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines.cs_hiz_downsample,
            );
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                desc.hiz_pipeline_layout,
                0,
                &[set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                desc.hiz_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&params),
            );
            dev.cmd_dispatch(cmd, ceil_div_u32(dst_w, 8), ceil_div_u32(dst_h, 8), 1);
        }
        src_w = dst_w;
        src_h = dst_h;
        prev_view = dst_view;
    }

    gpu.transition_image(cmd, hiz.tex, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
    mark_tx_texture(gpu, hiz.tex);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn encode_gtao_and_contact_shadows(
    gpu: &mut VulkanGpu,
    tx: &FrameTransaction,
    pipelines: &VulkanPipelines,
    desc: &mut VulkanDescriptors,
    env: &EnvironmentAssets,
    transient: &ViewTransientBuffers,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
    ts_rec: Option<&ActiveTimestampRecorder<'_>>,
) -> Result<(), GpuError> {
    let (Some(gbuf), Some(ao)) = (targets.aux_gbuf.as_ref(), targets.ao.as_ref()) else {
        return Ok(());
    };
    let slot = tx.slot();
    let cmd = tx.command_buffer();

    gpu.transition_image(
        cmd,
        gbuf.aux_depth,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;
    gpu.transition_image(
        cmd,
        gbuf.normal_rough,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;

    if let Some(ts) = ts_rec {
        ts.write_start(cmd, TS_GTAO_START);
    }

    let depth_view = gpu.vk_image_info(gbuf.aux_depth)?.default_view;
    let nrm_view = gpu.vk_image_info(gbuf.normal_rough)?.default_view;
    let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

    if plan.run_gtao {
        gpu.transition_image(cmd, ao.ao_raw, vk::ImageLayout::GENERAL)?;
        let raw_info = gpu.vk_image_info(ao.ao_raw)?;
        let set = desc.allocate(slot, desc.gtao_set_layout)?;
        let b0 = [vk::DescriptorBufferInfo {
            buffer: transient.frame_buf,
            offset: transient.frame_offset,
            range: transient.frame_size,
        }];
        let i1 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: depth_view,
            image_layout: ro,
        }];
        let i2 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: nrm_view,
            image_layout: ro,
        }];
        let i3 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: raw_info.default_view,
            image_layout: vk::ImageLayout::GENERAL,
        }];
        let s4 = [vk::DescriptorImageInfo {
            sampler: gpu.linear_clamp_sampler(),
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        }];
        let writes = [
            w_buf(set, 0, vk::DescriptorType::UNIFORM_BUFFER, &b0),
            w_img(set, 1, vk::DescriptorType::SAMPLED_IMAGE, &i1),
            w_img(set, 2, vk::DescriptorType::SAMPLED_IMAGE, &i2),
            w_img(set, 3, vk::DescriptorType::STORAGE_IMAGE, &i3),
            w_img(set, 4, vk::DescriptorType::SAMPLER, &s4),
        ];
        let dev = gpu.vk_device();
        unsafe {
            dev.update_descriptor_sets(&writes, &[]);
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines.cs_gtao);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                desc.gtao_pipeline_layout,
                0,
                &[set],
                &[],
            );
            dev.cmd_dispatch(
                cmd,
                ceil_div_u32(raw_info.extent_px.width, 8),
                ceil_div_u32(raw_info.extent_px.height, 8),
                1,
            );
        }
        gpu.transition_image(cmd, ao.ao_raw, ro)?;
    }

    let src_ao_id = if plan.run_gtao {
        ao.ao_raw
    } else {
        env.dummy_screen_ao
    };
    gpu.transition_image(cmd, src_ao_id, ro)?;
    gpu.transition_image(cmd, ao.ao_contact_full, vk::ImageLayout::GENERAL)?;

    {
        let src_ao_view = gpu.vk_image_info(src_ao_id)?.default_view;
        let dst_ao_view = gpu.vk_image_info(ao.ao_contact_full)?.default_view;
        let set = desc.allocate(slot, desc.gtao_upsample_set_layout)?;
        let b0 = [vk::DescriptorBufferInfo {
            buffer: transient.frame_buf,
            offset: transient.frame_offset,
            range: transient.frame_size,
        }];
        let i1 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: src_ao_view,
            image_layout: ro,
        }];
        let i2 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: depth_view,
            image_layout: ro,
        }];
        let i3 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: nrm_view,
            image_layout: ro,
        }];
        let i4 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: dst_ao_view,
            image_layout: vk::ImageLayout::GENERAL,
        }];
        let s5 = [vk::DescriptorImageInfo {
            sampler: gpu.linear_clamp_sampler(),
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        }];
        let writes = [
            w_buf(set, 0, vk::DescriptorType::UNIFORM_BUFFER, &b0),
            w_img(set, 1, vk::DescriptorType::SAMPLED_IMAGE, &i1),
            w_img(set, 2, vk::DescriptorType::SAMPLED_IMAGE, &i2),
            w_img(set, 3, vk::DescriptorType::SAMPLED_IMAGE, &i3),
            w_img(set, 4, vk::DescriptorType::STORAGE_IMAGE, &i4),
            w_img(set, 5, vk::DescriptorType::SAMPLER, &s5),
        ];
        let dev = gpu.vk_device();
        unsafe {
            dev.update_descriptor_sets(&writes, &[]);
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines.cs_gtao_upsample,
            );
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                desc.gtao_upsample_pipeline_layout,
                0,
                &[set],
                &[],
            );
            dev.cmd_dispatch(
                cmd,
                ceil_div_u32(plan.internal_extent.width, 8),
                ceil_div_u32(plan.internal_extent.height, 8),
                1,
            );
        }
    }

    gpu.transition_image(cmd, ao.ao_contact_full, ro)?;
    if let Some(ts) = ts_rec {
        ts.write_end(cmd, TS_GTAO_END);
    }

    mark_tx_texture(gpu, ao.ao_raw);
    mark_tx_texture(gpu, ao.ao_contact_full);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn encode_ssr_pass(
    gpu: &mut VulkanGpu,
    tx: &FrameTransaction,
    pipelines: &VulkanPipelines,
    desc: &mut VulkanDescriptors,
    env: &EnvironmentAssets,
    transient: &ViewTransientBuffers,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
    src_hdr: TextureId,
    ibl_cube_tex: TextureId,
    ts_rec: Option<&ActiveTimestampRecorder<'_>>,
) -> Result<TextureId, GpuError> {
    let (Some(gbuf), Some(hiz), Some(ssr)) = (
        targets.aux_gbuf.as_ref(),
        targets.hiz.as_ref(),
        targets.ssr.as_ref(),
    ) else {
        return Ok(src_hdr);
    };
    let slot = tx.slot();
    let cmd = tx.command_buffer();
    let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

    gpu.transition_image(cmd, src_hdr, ro)?;
    gpu.transition_image(cmd, gbuf.aux_depth, ro)?;
    gpu.transition_image(cmd, gbuf.normal_rough, ro)?;
    gpu.transition_image(cmd, hiz.tex, ro)?;
    gpu.transition_image(cmd, ibl_cube_tex, ro)?;
    gpu.transition_image(cmd, ssr.ssr_hdr, vk::ImageLayout::GENERAL)?;

    if let Some(ts) = ts_rec {
        ts.write_start(cmd, TS_SSR_START);
    }

    let set = desc.allocate(slot, desc.ssr_set_layout)?;
    let b0 = [vk::DescriptorBufferInfo {
        buffer: transient.frame_buf,
        offset: transient.frame_offset,
        range: transient.frame_size,
    }];
    let i1 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: gpu.vk_image_info(src_hdr)?.default_view,
        image_layout: ro,
    }];
    let i2 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: gpu.vk_image_info(gbuf.aux_depth)?.default_view,
        image_layout: ro,
    }];
    let i3 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: gpu.vk_image_info(gbuf.normal_rough)?.default_view,
        image_layout: ro,
    }];
    let i4 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: gpu.vk_image_info(hiz.tex)?.default_view,
        image_layout: ro,
    }];
    let i5 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: gpu.vk_image_info(ibl_cube_tex)?.default_view,
        image_layout: ro,
    }];
    let i6 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: gpu.vk_image_info(env.dfg_lut)?.default_view,
        image_layout: ro,
    }];
    let i7 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: gpu.vk_image_info(ssr.ssr_hdr)?.default_view,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let s8 = [vk::DescriptorImageInfo {
        sampler: gpu.linear_clamp_sampler(),
        image_view: vk::ImageView::null(),
        image_layout: vk::ImageLayout::UNDEFINED,
    }];
    let writes = [
        w_buf(set, 0, vk::DescriptorType::UNIFORM_BUFFER, &b0),
        w_img(set, 1, vk::DescriptorType::SAMPLED_IMAGE, &i1),
        w_img(set, 2, vk::DescriptorType::SAMPLED_IMAGE, &i2),
        w_img(set, 3, vk::DescriptorType::SAMPLED_IMAGE, &i3),
        w_img(set, 4, vk::DescriptorType::SAMPLED_IMAGE, &i4),
        w_img(set, 5, vk::DescriptorType::SAMPLED_IMAGE, &i5),
        w_img(set, 6, vk::DescriptorType::SAMPLED_IMAGE, &i6),
        w_img(set, 7, vk::DescriptorType::STORAGE_IMAGE, &i7),
        w_img(set, 8, vk::DescriptorType::SAMPLER, &s8),
    ];
    let dev = gpu.vk_device();
    unsafe {
        dev.update_descriptor_sets(&writes, &[]);
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines.cs_ssr);
        dev.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            desc.ssr_pipeline_layout,
            0,
            &[set],
            &[],
        );
        dev.cmd_dispatch(
            cmd,
            ceil_div_u32(plan.internal_extent.width, 8),
            ceil_div_u32(plan.internal_extent.height, 8),
            1,
        );
    }

    gpu.transition_image(cmd, ssr.ssr_hdr, ro)?;
    if let Some(ts) = ts_rec {
        ts.write_end(cmd, TS_SSR_END);
    }
    mark_tx_texture(gpu, ssr.ssr_hdr);
    Ok(ssr.ssr_hdr)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_sss_separable_passes(
    gpu: &mut VulkanGpu,
    tx: &FrameTransaction,
    pipelines: &VulkanPipelines,
    desc: &mut VulkanDescriptors,
    env: &EnvironmentAssets,
    transient: &ViewTransientBuffers,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
    src_hdr: TextureId,
) -> Result<TextureId, GpuError> {
    let (Some(gbuf), Some(sss)) = (targets.aux_gbuf.as_ref(), targets.sss.as_ref()) else {
        return Ok(src_hdr);
    };
    let skin_mask_id = targets
        .skin_mask
        .as_ref()
        .map(|s| s.mask)
        .unwrap_or(env.dummy_skin_mask_r8);

    let slot = tx.slot();
    let cmd = tx.command_buffer();
    let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

    gpu.transition_image(cmd, gbuf.aux_depth, ro)?;
    gpu.transition_image(cmd, gbuf.normal_rough, ro)?;
    gpu.transition_image(cmd, skin_mask_id, ro)?;

    let inv_w = 1.0 / (plan.internal_extent.width.max(1) as f32);
    let inv_h = 1.0 / (plan.internal_extent.height.max(1) as f32);
    let depth_view = gpu.vk_image_info(gbuf.aux_depth)?.default_view;
    let nrm_view = gpu.vk_image_info(gbuf.normal_rough)?.default_view;
    let mask_view = gpu.vk_image_info(skin_mask_id)?.default_view;

    for (dir, in_id, out_id) in [
        ([1.0_f32, 0.0_f32], src_hdr, sss.ping),
        ([0.0_f32, 1.0_f32], sss.ping, sss.pong),
    ] {
        gpu.transition_image(cmd, in_id, ro)?;
        gpu.transition_image(cmd, out_id, vk::ImageLayout::GENERAL)?;

        let params = SssSeparableParams {
            dir_and_inv_res: [dir[0], dir[1], inv_w, inv_h],
            profile_params: [2.8, 7.0, 0.0028, 0.78],
        };
        let set = desc.allocate(slot, desc.sss_set_layout)?;
        let b0 = [vk::DescriptorBufferInfo {
            buffer: transient.frame_buf,
            offset: transient.frame_offset,
            range: transient.frame_size,
        }];
        let i1 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: gpu.vk_image_info(in_id)?.default_view,
            image_layout: ro,
        }];
        let i2 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: depth_view,
            image_layout: ro,
        }];
        let i3 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: nrm_view,
            image_layout: ro,
        }];
        let i4 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: mask_view,
            image_layout: ro,
        }];
        let i5 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: gpu.vk_image_info(out_id)?.default_view,
            image_layout: vk::ImageLayout::GENERAL,
        }];
        let s6 = [vk::DescriptorImageInfo {
            sampler: gpu.linear_clamp_sampler(),
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        }];
        let writes = [
            w_buf(set, 0, vk::DescriptorType::UNIFORM_BUFFER, &b0),
            w_img(set, 1, vk::DescriptorType::SAMPLED_IMAGE, &i1),
            w_img(set, 2, vk::DescriptorType::SAMPLED_IMAGE, &i2),
            w_img(set, 3, vk::DescriptorType::SAMPLED_IMAGE, &i3),
            w_img(set, 4, vk::DescriptorType::SAMPLED_IMAGE, &i4),
            w_img(set, 5, vk::DescriptorType::STORAGE_IMAGE, &i5),
            w_img(set, 6, vk::DescriptorType::SAMPLER, &s6),
        ];
        let dev = gpu.vk_device();
        unsafe {
            dev.update_descriptor_sets(&writes, &[]);
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines.cs_sss_separable,
            );
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                desc.sss_pipeline_layout,
                0,
                &[set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                desc.sss_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&params),
            );
            dev.cmd_dispatch(
                cmd,
                ceil_div_u32(plan.internal_extent.width, 8),
                ceil_div_u32(plan.internal_extent.height, 8),
                1,
            );
        }
    }

    gpu.transition_image(cmd, sss.pong, ro)?;
    mark_tx_texture(gpu, sss.ping);
    mark_tx_texture(gpu, sss.pong);
    Ok(sss.pong)
}
