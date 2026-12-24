//! Vulkan 1.4 Post-FX passes: 8-Sample Halton(2,3) TAA, 5-Mip Karis/Tent Bloom, Half-Res DoF,
//! and Final Post-Tonemap (`B8G8R8A8_SRGB`).

use primat_gpu::vulkan_sys::vk;
use primat_gpu::{FrameTransaction, GpuError, TextureId, VulkanGpu};

use crate::abi::{BloomParams, DofParams, TaaParams};
use crate::environment::EnvironmentAssets;
use crate::plan::FramePlan3d;
use crate::targets::ViewGpuTargets;
use crate::vulkan::descriptors::VulkanDescriptors;
use crate::vulkan::passes::{
    ViewTransientBuffers, ceil_div_u32, mark_tx_texture, set_flipped_viewport_and_scissor, w_buf,
    w_img,
};
use crate::vulkan::pipeline::VulkanPipelines;
use crate::vulkan::timing::{ActiveTimestampRecorder, TS_POST_END, TS_POST_START};

#[allow(clippy::too_many_arguments)]
pub fn encode_taa_pass(
    gpu: &mut VulkanGpu,
    tx: &FrameTransaction,
    pipelines: &VulkanPipelines,
    desc: &mut VulkanDescriptors,
    transient: &ViewTransientBuffers,
    targets: &mut ViewGpuTargets,
    plan: &FramePlan3d,
    curr_hdr: TextureId,
    reset_history: bool,
) -> Result<TextureId, GpuError> {
    let (Some(gbuf), Some(taa)) = (targets.aux_gbuf.as_ref(), targets.taa.as_mut()) else {
        return Ok(curr_hdr);
    };

    let slot = tx.slot();
    let cmd = tx.command_buffer();
    let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

    let write_idx = taa.write_idx;
    let read_idx = 1 - write_idx;
    let effective_reset = reset_history || !taa.has_valid_history;
    let dst_history_id = taa.history[write_idx];
    let prev_history_id = taa.history[read_idx];

    // Transition all sampled inputs (including UNDEFINED history/prev targets on frame 0!) to SHADER_READ_ONLY_OPTIMAL
    gpu.transition_image(cmd, curr_hdr, ro)?;
    gpu.transition_image(cmd, prev_history_id, ro)?;
    gpu.transition_image(cmd, gbuf.velocity, ro)?;
    gpu.transition_image(cmd, gbuf.aux_depth, ro)?;
    gpu.transition_image(cmd, taa.prev_depth, ro)?;
    gpu.transition_image(cmd, gbuf.normal_rough, ro)?;
    gpu.transition_image(cmd, taa.prev_normal_rough, ro)?;
    gpu.transition_image(cmd, dst_history_id, vk::ImageLayout::GENERAL)?;

    let inv_w = 1.0 / (plan.internal_extent.width.max(1) as f32);
    let inv_h = 1.0 / (plan.internal_extent.height.max(1) as f32);
    let (eff_feedback, eff_gamma) = if plan.static_taa_step {
        (1.0 / ((plan.taa_sample_index + 1).max(1) as f32), 2.85)
    } else {
        (plan.frame_uniforms.post_params1[2], 1.25)
    };
    let taa_params = TaaParams {
        inv_res_feedback_gamma: [inv_w, inv_h, eff_feedback, eff_gamma],
        disocc_params: [0.0015, 0.02, 0.88, if effective_reset { 1.0 } else { 0.0 }],
    };

    {
        let set = desc.allocate(slot, desc.taa_set_layout)?;
        let b0 = [vk::DescriptorBufferInfo {
            buffer: transient.frame_buf,
            offset: transient.frame_offset,
            range: transient.frame_size,
        }];
        let i1 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: gpu.vk_image_info(curr_hdr)?.default_view,
            image_layout: ro,
        }];
        let i2 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: gpu.vk_image_info(prev_history_id)?.default_view,
            image_layout: ro,
        }];
        let i3 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: gpu.vk_image_info(gbuf.velocity)?.default_view,
            image_layout: ro,
        }];
        let i4 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: gpu.vk_image_info(gbuf.aux_depth)?.default_view,
            image_layout: ro,
        }];
        let i5 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: gpu.vk_image_info(taa.prev_depth)?.default_view,
            image_layout: ro,
        }];
        let i6 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: gpu.vk_image_info(gbuf.normal_rough)?.default_view,
            image_layout: ro,
        }];
        let i7 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: gpu.vk_image_info(taa.prev_normal_rough)?.default_view,
            image_layout: ro,
        }];
        let i8 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: gpu.vk_image_info(dst_history_id)?.default_view,
            image_layout: vk::ImageLayout::GENERAL,
        }];
        let s9 = [vk::DescriptorImageInfo {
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
            w_img(set, 7, vk::DescriptorType::SAMPLED_IMAGE, &i7),
            w_img(set, 8, vk::DescriptorType::STORAGE_IMAGE, &i8),
            w_img(set, 9, vk::DescriptorType::SAMPLER, &s9),
        ];
        let dev = gpu.vk_device();
        unsafe {
            dev.update_descriptor_sets(&writes, &[]);
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines.cs_taa);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                desc.taa_pipeline_layout,
                0,
                &[set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                desc.taa_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&taa_params),
            );
            dev.cmd_dispatch(
                cmd,
                ceil_div_u32(plan.internal_extent.width, 8),
                ceil_div_u32(plan.internal_extent.height, 8),
                1,
            );
        }
    }

    gpu.transition_image(cmd, dst_history_id, ro)?;

    // Copy current aux_depth -> prev_depth and normal_rough -> prev_normal_rough
    {
        gpu.transition_image(cmd, gbuf.aux_depth, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        gpu.transition_image(cmd, taa.prev_depth, vk::ImageLayout::TRANSFER_DST_OPTIMAL)?;
        gpu.transition_image(
            cmd,
            gbuf.normal_rough,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        gpu.transition_image(
            cmd,
            taa.prev_normal_rough,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        )?;

        let ext3 = vk::Extent3D {
            width: plan.internal_extent.width,
            height: plan.internal_extent.height,
            depth: 1,
        };
        let depth_copy = [vk::ImageCopy2::default()
            .src_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .dst_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .extent(ext3)];
        let d_src = gpu.vk_image_info(gbuf.aux_depth)?.image;
        let d_dst = gpu.vk_image_info(taa.prev_depth)?.image;
        let d_info = vk::CopyImageInfo2::default()
            .src_image(d_src)
            .src_image_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .dst_image(d_dst)
            .dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .regions(&depth_copy);

        let color_copy = [vk::ImageCopy2::default()
            .src_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .dst_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .extent(ext3)];
        let n_src = gpu.vk_image_info(gbuf.normal_rough)?.image;
        let n_dst = gpu.vk_image_info(taa.prev_normal_rough)?.image;
        let n_info = vk::CopyImageInfo2::default()
            .src_image(n_src)
            .src_image_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .dst_image(n_dst)
            .dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .regions(&color_copy);

        unsafe {
            gpu.vk_device().cmd_copy_image2(cmd, &d_info);
            gpu.vk_device().cmd_copy_image2(cmd, &n_info);
        }

        gpu.transition_image(cmd, gbuf.aux_depth, ro)?;
        gpu.transition_image(cmd, taa.prev_depth, ro)?;
        gpu.transition_image(cmd, gbuf.normal_rough, ro)?;
        gpu.transition_image(cmd, taa.prev_normal_rough, ro)?;
    }

    taa.write_idx = 1 - write_idx;
    taa.has_valid_history = true;

    mark_tx_texture(gpu, dst_history_id);
    mark_tx_texture(gpu, taa.prev_depth);
    mark_tx_texture(gpu, taa.prev_normal_rough);
    Ok(dst_history_id)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_bloom_passes(
    gpu: &mut VulkanGpu,
    tx: &FrameTransaction,
    pipelines: &VulkanPipelines,
    desc: &mut VulkanDescriptors,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
    scene_hdr: TextureId,
    post_ts_started: &mut bool,
    ts_rec: Option<&ActiveTimestampRecorder<'_>>,
) -> Result<Option<TextureId>, GpuError> {
    let Some(ref bloom) = targets.bloom else {
        return Ok(None);
    };
    if bloom.down.len() < 5 || bloom.up.len() < 4 {
        return Ok(None);
    }

    let slot = tx.slot();
    let cmd = tx.command_buffer();
    let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

    if !*post_ts_started {
        *post_ts_started = true;
        if let Some(ts) = ts_rec {
            ts.write_start(cmd, TS_POST_START);
        }
    }

    let thresh = plan.frame_uniforms.post_params3[0];
    let knee = plan.frame_uniforms.post_params3[1];
    let hclamp = plan.frame_uniforms.post_params3[2];

    let mut src_id = scene_hdr;
    for lvl in 0..5usize {
        let dst_id = bloom.down[lvl];
        gpu.transition_image(cmd, src_id, ro)?;
        gpu.transition_image(cmd, dst_id, vk::ImageLayout::GENERAL)?;

        let src_info = gpu.vk_image_info(src_id)?;
        let dst_info = gpu.vk_image_info(dst_id)?;
        let sw = src_info.extent_px.width.max(1) as f32;
        let sh = src_info.extent_px.height.max(1) as f32;

        let params = BloomParams {
            texel_threshold_knee: [1.0 / sw, 1.0 / sh, thresh, knee],
            radius_clamp_mip: [1.0, hclamp, lvl as f32, if lvl == 0 { 1.0 } else { 0.0 }],
        };
        let set = desc.allocate(slot, desc.bloom_down_set_layout)?;
        let i0 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: src_info.default_view,
            image_layout: ro,
        }];
        let i1 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: dst_info.default_view,
            image_layout: vk::ImageLayout::GENERAL,
        }];
        let s2 = [vk::DescriptorImageInfo {
            sampler: gpu.linear_clamp_sampler(),
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        }];
        let writes = [
            w_img(set, 0, vk::DescriptorType::SAMPLED_IMAGE, &i0),
            w_img(set, 1, vk::DescriptorType::STORAGE_IMAGE, &i1),
            w_img(set, 2, vk::DescriptorType::SAMPLER, &s2),
        ];
        let dev = gpu.vk_device();
        unsafe {
            dev.update_descriptor_sets(&writes, &[]);
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines.cs_bloom_downsample,
            );
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                desc.bloom_down_pipeline_layout,
                0,
                &[set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                desc.bloom_down_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&params),
            );
            dev.cmd_dispatch(
                cmd,
                ceil_div_u32(dst_info.extent_px.width, 8),
                ceil_div_u32(dst_info.extent_px.height, 8),
                1,
            );
        }
        gpu.transition_image(cmd, dst_id, ro)?;
        mark_tx_texture(gpu, dst_id);
        src_id = dst_id;
    }

    let mut smaller_id = bloom.down[4];
    for lvl in (0..4usize).rev() {
        let current_id = bloom.down[lvl];
        let dst_id = bloom.up[lvl];
        gpu.transition_image(cmd, smaller_id, ro)?;
        gpu.transition_image(cmd, current_id, ro)?;
        gpu.transition_image(cmd, dst_id, vk::ImageLayout::GENERAL)?;

        let smaller_info = gpu.vk_image_info(smaller_id)?;
        let current_info = gpu.vk_image_info(current_id)?;
        let dst_info = gpu.vk_image_info(dst_id)?;
        let sw = smaller_info.extent_px.width.max(1) as f32;
        let sh = smaller_info.extent_px.height.max(1) as f32;

        let params = BloomParams {
            texel_threshold_knee: [1.0 / sw, 1.0 / sh, 0.0, 0.0],
            radius_clamp_mip: [1.0, hclamp, lvl as f32, 0.0],
        };
        let set = desc.allocate(slot, desc.bloom_up_set_layout)?;
        let i0 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: smaller_info.default_view,
            image_layout: ro,
        }];
        let i1 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: current_info.default_view,
            image_layout: ro,
        }];
        let i2 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: dst_info.default_view,
            image_layout: vk::ImageLayout::GENERAL,
        }];
        let s3 = [vk::DescriptorImageInfo {
            sampler: gpu.linear_clamp_sampler(),
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        }];
        let writes = [
            w_img(set, 0, vk::DescriptorType::SAMPLED_IMAGE, &i0),
            w_img(set, 1, vk::DescriptorType::SAMPLED_IMAGE, &i1),
            w_img(set, 2, vk::DescriptorType::STORAGE_IMAGE, &i2),
            w_img(set, 3, vk::DescriptorType::SAMPLER, &s3),
        ];
        let dev = gpu.vk_device();
        unsafe {
            dev.update_descriptor_sets(&writes, &[]);
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines.cs_bloom_upsample,
            );
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                desc.bloom_up_pipeline_layout,
                0,
                &[set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                desc.bloom_up_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&params),
            );
            dev.cmd_dispatch(
                cmd,
                ceil_div_u32(dst_info.extent_px.width, 8),
                ceil_div_u32(dst_info.extent_px.height, 8),
                1,
            );
        }
        gpu.transition_image(cmd, dst_id, ro)?;
        mark_tx_texture(gpu, dst_id);
        smaller_id = dst_id;
    }

    Ok(Some(bloom.up[0]))
}

#[allow(clippy::too_many_arguments)]
pub fn encode_dof_passes(
    gpu: &mut VulkanGpu,
    tx: &FrameTransaction,
    pipelines: &VulkanPipelines,
    desc: &mut VulkanDescriptors,
    transient: &ViewTransientBuffers,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
    scene_hdr: TextureId,
    post_ts_started: &mut bool,
    ts_rec: Option<&ActiveTimestampRecorder<'_>>,
) -> Result<Option<TextureId>, GpuError> {
    let Some(ref dof) = targets.dof else {
        return Ok(None);
    };
    let depth_id = targets
        .aux_gbuf
        .as_ref()
        .map(|g| g.aux_depth)
        .unwrap_or(targets.main_depth);

    let slot = tx.slot();
    let cmd = tx.command_buffer();
    let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

    if !*post_ts_started {
        *post_ts_started = true;
        if let Some(ts) = ts_rec {
            ts.write_start(cmd, TS_POST_START);
        }
    }

    gpu.transition_image(cmd, scene_hdr, ro)?;
    gpu.transition_image(cmd, depth_id, ro)?;
    gpu.transition_image(cmd, dof.coc, vk::ImageLayout::GENERAL)?;

    let coc_info = gpu.vk_image_info(dof.coc)?;
    let w = coc_info.extent_px.width;
    let h = coc_info.extent_px.height;
    let dof_params = DofParams {
        lens_params: [
            plan.frame_uniforms.post_params2[1],
            plan.frame_uniforms.post_params2[0],
            plan.frame_uniforms.post_params2[2],
            plan.frame_uniforms.camera_near_far_aspect_focus[0],
        ],
        inv_res_far: [
            1.0 / (w.max(1) as f32),
            1.0 / (h.max(1) as f32),
            plan.frame_uniforms.camera_near_far_aspect_focus[1],
            0.5,
        ],
    };

    // 1. Signed CoC
    {
        let set = desc.allocate(slot, desc.gtao_set_layout)?;
        let b0 = [vk::DescriptorBufferInfo {
            buffer: transient.frame_buf,
            offset: transient.frame_offset,
            range: transient.frame_size,
        }];
        let i1 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: gpu.vk_image_info(scene_hdr)?.default_view,
            image_layout: ro,
        }];
        let i2 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: gpu.vk_image_info(depth_id)?.default_view,
            image_layout: ro,
        }];
        let i3 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: coc_info.default_view,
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
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines.cs_dof_coc);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                desc.gtao_pipeline_layout,
                0,
                &[set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                desc.gtao_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&dof_params),
            );
            dev.cmd_dispatch(cmd, ceil_div_u32(w, 8), ceil_div_u32(h, 8), 1);
        }
    }

    gpu.transition_image(cmd, dof.coc, ro)?;
    gpu.transition_image(cmd, dof.out, vk::ImageLayout::GENERAL)?;

    // 2. Separated Near/Far Gather
    {
        let out_info = gpu.vk_image_info(dof.out)?;
        let set = desc.allocate(slot, desc.bloom_down_set_layout)?;
        let i0 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: coc_info.default_view,
            image_layout: ro,
        }];
        let i1 = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: out_info.default_view,
            image_layout: vk::ImageLayout::GENERAL,
        }];
        let s2 = [vk::DescriptorImageInfo {
            sampler: gpu.linear_clamp_sampler(),
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        }];
        let writes = [
            w_img(set, 0, vk::DescriptorType::SAMPLED_IMAGE, &i0),
            w_img(set, 1, vk::DescriptorType::STORAGE_IMAGE, &i1),
            w_img(set, 2, vk::DescriptorType::SAMPLER, &s2),
        ];
        let dev = gpu.vk_device();
        unsafe {
            dev.update_descriptor_sets(&writes, &[]);
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines.cs_dof_gather,
            );
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                desc.bloom_down_pipeline_layout,
                0,
                &[set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                desc.bloom_down_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&dof_params),
            );
            dev.cmd_dispatch(cmd, ceil_div_u32(w, 8), ceil_div_u32(h, 8), 1);
        }
    }

    gpu.transition_image(cmd, dof.out, ro)?;
    mark_tx_texture(gpu, dof.coc);
    mark_tx_texture(gpu, dof.out);
    Ok(Some(dof.out))
}

#[allow(clippy::too_many_arguments)]
pub fn encode_post_tonemap_pass(
    gpu: &mut VulkanGpu,
    tx: &FrameTransaction,
    pipelines: &VulkanPipelines,
    desc: &mut VulkanDescriptors,
    env: &EnvironmentAssets,
    transient: &ViewTransientBuffers,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
    scene_hdr: TextureId,
    bloom_tex: Option<TextureId>,
    dof_tex: Option<TextureId>,
    dst_sdr: TextureId,
    post_ts_started: &mut bool,
    ts_rec: Option<&ActiveTimestampRecorder<'_>>,
) -> Result<(), GpuError> {
    let slot = tx.slot();
    let cmd = tx.command_buffer();
    let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

    if !*post_ts_started {
        *post_ts_started = true;
        if let Some(ts) = ts_rec {
            ts.write_start(cmd, TS_POST_START);
        }
    }

    let bloom_id = bloom_tex.unwrap_or(env.dummy_black_hdr);
    let dof_id = dof_tex.unwrap_or(env.dummy_black_hdr);
    let vel_id = targets
        .aux_gbuf
        .as_ref()
        .map(|g| g.velocity)
        .unwrap_or(env.dummy_black_hdr);

    gpu.transition_image(cmd, scene_hdr, ro)?;
    gpu.transition_image(cmd, bloom_id, ro)?;
    gpu.transition_image(cmd, dof_id, ro)?;
    gpu.transition_image(cmd, vel_id, ro)?;
    gpu.transition_image(cmd, dst_sdr, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;

    let set = desc.allocate(slot, desc.post_tonemap_set_layout)?;
    let b0 = [vk::DescriptorBufferInfo {
        buffer: transient.frame_buf,
        offset: transient.frame_offset,
        range: transient.frame_size,
    }];
    let i1 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: gpu.vk_image_info(scene_hdr)?.default_view,
        image_layout: ro,
    }];
    let i2 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: gpu.vk_image_info(bloom_id)?.default_view,
        image_layout: ro,
    }];
    let i3 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: gpu.vk_image_info(dof_id)?.default_view,
        image_layout: ro,
    }];
    let i4 = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: gpu.vk_image_info(vel_id)?.default_view,
        image_layout: ro,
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
        w_img(set, 4, vk::DescriptorType::SAMPLED_IMAGE, &i4),
        w_img(set, 5, vk::DescriptorType::SAMPLER, &s5),
    ];
    let dst_view = gpu.vk_image_info(dst_sdr)?.default_view;
    let color_att = [vk::RenderingAttachmentInfo::default()
        .image_view(dst_view)
        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .load_op(vk::AttachmentLoadOp::DONT_CARE)
        .store_op(vk::AttachmentStoreOp::STORE)];
    let render_info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: plan.output_extent.width,
                height: plan.output_extent.height,
            },
        })
        .layer_count(1)
        .color_attachments(&color_att);

    unsafe {
        let dev = gpu.vk_device();
        dev.update_descriptor_sets(&writes, &[]);
        dev.cmd_begin_rendering(cmd, &render_info);
        set_flipped_viewport_and_scissor(dev, cmd, plan.output_extent);
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipelines.post_tonemap);
        dev.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            desc.post_tonemap_pipeline_layout,
            0,
            &[set],
            &[],
        );
        dev.cmd_draw(cmd, 3, 1, 0, 0);
        dev.cmd_end_rendering(cmd);
    }

    // Leave dst_sdr in SHADER_READ_ONLY_OPTIMAL for downstream viewport composition / readback!
    gpu.transition_image(cmd, dst_sdr, ro)?;

    if let Some(ts) = ts_rec {
        ts.write_end(cmd, TS_POST_END);
    }

    mark_tx_texture(gpu, dst_sdr);
    Ok(())
}
