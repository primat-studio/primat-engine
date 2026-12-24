//! Metal 3.1 compute screen-space passes: Hi-Z pyramid, GTAO + Contact Shadows, SSR, and Separable SSS.

use primat_gpu::metal_sys::objc2::runtime::ProtocolObject;
use primat_gpu::metal_sys::objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLCounterSampleBuffer, MTLSize,
    MTLTexture,
};
use primat_gpu::{FrameTransaction, GpuError, MetalGpu, TextureId};

use crate::abi::{FrameUniforms, HiZParams, SssSeparableParams};
use crate::environment::EnvironmentAssets;
use crate::metal::passes::{bytes_ptr, ceil_div, mark_tx_texture};
use crate::metal::pipeline::MetalPipelines;
use crate::metal::sampling::MetalSamplers;
use crate::metal::timing::{
    TS_GTAO_END, TS_GTAO_START, TS_SSR_END, TS_SSR_START, begin_compute_encoder_timed,
};
use crate::plan::FramePlan3d;
use crate::targets::ViewGpuTargets;

pub fn encode_hiz_pyramid(
    gpu: &mut MetalGpu,
    tx: &FrameTransaction,
    pipelines: &MetalPipelines,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
) -> Result<(), GpuError> {
    let (Some(gbuf), Some(hiz)) = (targets.aux_gbuf.as_ref(), targets.hiz.as_ref()) else {
        return Ok(());
    };
    let depth_mtl = gpu.mtl_texture(gbuf.aux_depth)?;
    let mip0 = gpu.create_texture_mip_view(hiz.tex, 0, 0)?;

    {
        let enc = tx
            .command_buffer()
            .computeCommandEncoder()
            .ok_or_else(|| GpuError::Backend("failed creating hiz_init compute encoder".into()))?;
        enc.setComputePipelineState(&pipelines.cs_hiz_init);
        unsafe {
            enc.setTexture_atIndex(Some(depth_mtl), 0);
            enc.setTexture_atIndex(Some(&mip0), 1);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: ceil_div(plan.internal_extent.width as usize, 8),
                    height: ceil_div(plan.internal_extent.height as usize, 8),
                    depth: 1,
                },
                MTLSize {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            );
        }
        enc.endEncoding();
    }

    let mut src_w = plan.internal_extent.width;
    let mut src_h = plan.internal_extent.height;
    let mut prev_view = mip0;
    for lvl in 1..hiz.mip_levels {
        let dst_w = (src_w >> 1).max(1);
        let dst_h = (src_h >> 1).max(1);
        let dst_view = gpu.create_texture_mip_view(hiz.tex, lvl, 0)?;
        let params = HiZParams {
            src_dst_dims: [src_w, src_h, dst_w, dst_h],
        };
        let enc = tx
            .command_buffer()
            .computeCommandEncoder()
            .ok_or_else(|| GpuError::Backend("failed creating hiz_downsample encoder".into()))?;
        enc.setComputePipelineState(&pipelines.cs_hiz_downsample);
        unsafe {
            enc.setBytes_length_atIndex(
                bytes_ptr(&params),
                std::mem::size_of::<HiZParams>(),
                0,
            );
            enc.setTexture_atIndex(Some(&prev_view), 0);
            enc.setTexture_atIndex(Some(&dst_view), 1);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: ceil_div(dst_w as usize, 8),
                    height: ceil_div(dst_h as usize, 8),
                    depth: 1,
                },
                MTLSize {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            );
        }
        enc.endEncoding();
        src_w = dst_w;
        src_h = dst_h;
        prev_view = dst_view;
    }

    mark_tx_texture(gpu, hiz.tex);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn encode_gtao_and_contact_shadows(
    gpu: &mut MetalGpu,
    tx: &FrameTransaction,
    pipelines: &MetalPipelines,
    samplers: &MetalSamplers,
    env: &EnvironmentAssets,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
    sample_buf: Option<&ProtocolObject<dyn MTLCounterSampleBuffer>>,
) -> Result<(), GpuError> {
    let (Some(gbuf), Some(ao)) = (targets.aux_gbuf.as_ref(), targets.ao.as_ref()) else {
        return Ok(());
    };
    let depth_mtl = gpu.mtl_texture(gbuf.aux_depth)?;
    let nrm_mtl = gpu.mtl_texture(gbuf.normal_rough)?;
    let ao_raw_mtl = gpu.mtl_texture(ao.ao_raw)?;
    let ao_full_mtl = gpu.mtl_texture(ao.ao_contact_full)?;
    let dummy_ao_mtl = gpu.mtl_texture(env.dummy_screen_ao)?;

    if plan.run_gtao {
        let raw_w = ao_raw_mtl.width();
        let raw_h = ao_raw_mtl.height();
        let enc = begin_compute_encoder_timed(
            tx.command_buffer(),
            sample_buf,
            Some(TS_GTAO_START),
            None,
        )
        .ok_or_else(|| GpuError::Backend("failed creating cs_gtao encoder".into()))?;
        enc.setComputePipelineState(&pipelines.cs_gtao);
        unsafe {
            enc.setBytes_length_atIndex(
                bytes_ptr(&plan.frame_uniforms),
                std::mem::size_of::<FrameUniforms>(),
                0,
            );
            enc.setTexture_atIndex(Some(depth_mtl), 0);
            enc.setTexture_atIndex(Some(nrm_mtl), 1);
            enc.setTexture_atIndex(Some(ao_raw_mtl), 2);
            enc.setSamplerState_atIndex(Some(&samplers.linear_clamp), 0);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: ceil_div(raw_w, 8),
                    height: ceil_div(raw_h, 8),
                    depth: 1,
                },
                MTLSize {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            );
        }
        enc.endEncoding();
    }

    {
        let src_ao_mtl = if plan.run_gtao {
            ao_raw_mtl
        } else {
            dummy_ao_mtl
        };
        let enc = begin_compute_encoder_timed(
            tx.command_buffer(),
            sample_buf,
            (!plan.run_gtao).then_some(TS_GTAO_START),
            Some(TS_GTAO_END),
        )
        .ok_or_else(|| GpuError::Backend("failed creating cs_gtao_upsample encoder".into()))?;
        enc.setComputePipelineState(&pipelines.cs_gtao_upsample);
        unsafe {
            enc.setBytes_length_atIndex(
                bytes_ptr(&plan.frame_uniforms),
                std::mem::size_of::<FrameUniforms>(),
                0,
            );
            enc.setTexture_atIndex(Some(src_ao_mtl), 0);
            enc.setTexture_atIndex(Some(depth_mtl), 1);
            enc.setTexture_atIndex(Some(nrm_mtl), 2);
            enc.setTexture_atIndex(Some(ao_full_mtl), 3);
            enc.setSamplerState_atIndex(Some(&samplers.linear_clamp), 0);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: ceil_div(plan.internal_extent.width as usize, 8),
                    height: ceil_div(plan.internal_extent.height as usize, 8),
                    depth: 1,
                },
                MTLSize {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            );
        }
        enc.endEncoding();
    }

    mark_tx_texture(gpu, ao.ao_raw);
    mark_tx_texture(gpu, ao.ao_contact_full);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn encode_ssr_pass(
    gpu: &mut MetalGpu,
    tx: &FrameTransaction,
    pipelines: &MetalPipelines,
    samplers: &MetalSamplers,
    env: &EnvironmentAssets,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
    src_hdr: TextureId,
    ibl_cube_tex: TextureId,
    sample_buf: Option<&ProtocolObject<dyn MTLCounterSampleBuffer>>,
) -> Result<TextureId, GpuError> {
    let (Some(gbuf), Some(hiz), Some(ssr)) = (
        targets.aux_gbuf.as_ref(),
        targets.hiz.as_ref(),
        targets.ssr.as_ref(),
    ) else {
        return Ok(src_hdr);
    };

    let src_mtl = gpu.mtl_texture(src_hdr)?;
    let depth_mtl = gpu.mtl_texture(gbuf.aux_depth)?;
    let nrm_mtl = gpu.mtl_texture(gbuf.normal_rough)?;
    let hiz_mtl = gpu.mtl_texture(hiz.tex)?;
    let ibl_mtl = gpu.mtl_texture(ibl_cube_tex)?;
    let dfg_mtl = gpu.mtl_texture(env.dfg_lut)?;
    let dst_mtl = gpu.mtl_texture(ssr.ssr_hdr)?;

    let enc = begin_compute_encoder_timed(
        tx.command_buffer(),
        sample_buf,
        Some(TS_SSR_START),
        Some(TS_SSR_END),
    )
    .ok_or_else(|| GpuError::Backend("failed creating cs_ssr encoder".into()))?;
    enc.setComputePipelineState(&pipelines.cs_ssr);
    unsafe {
        enc.setBytes_length_atIndex(
            bytes_ptr(&plan.frame_uniforms),
            std::mem::size_of::<FrameUniforms>(),
            0,
        );
        enc.setTexture_atIndex(Some(src_mtl), 0);
        enc.setTexture_atIndex(Some(depth_mtl), 1);
        enc.setTexture_atIndex(Some(nrm_mtl), 2);
        enc.setTexture_atIndex(Some(hiz_mtl), 3);
        enc.setTexture_atIndex(Some(ibl_mtl), 4);
        enc.setTexture_atIndex(Some(dfg_mtl), 5);
        enc.setTexture_atIndex(Some(dst_mtl), 6);
        enc.setSamplerState_atIndex(Some(&samplers.linear_clamp), 0);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: ceil_div(plan.internal_extent.width as usize, 8),
                height: ceil_div(plan.internal_extent.height as usize, 8),
                depth: 1,
            },
            MTLSize {
                width: 8,
                height: 8,
                depth: 1,
            },
        );
    }
    enc.endEncoding();
    mark_tx_texture(gpu, ssr.ssr_hdr);
    Ok(ssr.ssr_hdr)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_sss_separable_passes(
    gpu: &mut MetalGpu,
    tx: &FrameTransaction,
    pipelines: &MetalPipelines,
    samplers: &MetalSamplers,
    env: &EnvironmentAssets,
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

    let inv_w = 1.0 / (plan.internal_extent.width.max(1) as f32);
    let inv_h = 1.0 / (plan.internal_extent.height.max(1) as f32);
    let depth_mtl = gpu.mtl_texture(gbuf.aux_depth)?;
    let nrm_mtl = gpu.mtl_texture(gbuf.normal_rough)?;
    let mask_mtl = gpu.mtl_texture(skin_mask_id)?;
    let src_mtl = gpu.mtl_texture(src_hdr)?;
    let ping_mtl = gpu.mtl_texture(sss.ping)?;
    let pong_mtl = gpu.mtl_texture(sss.pong)?;

    for (dir, in_tex, out_tex) in [
        ([1.0_f32, 0.0_f32], src_mtl, ping_mtl),
        ([0.0_f32, 1.0_f32], ping_mtl, pong_mtl),
    ] {
        let params = SssSeparableParams {
            dir_and_inv_res: [dir[0], dir[1], inv_w, inv_h],
            profile_params: [2.8, 7.0, 0.0028, 0.78],
        };
        let enc = tx
            .command_buffer()
            .computeCommandEncoder()
            .ok_or_else(|| GpuError::Backend("failed creating sss separable encoder".into()))?;
        enc.setComputePipelineState(&pipelines.cs_sss_separable);
        unsafe {
            enc.setBytes_length_atIndex(
                bytes_ptr(&plan.frame_uniforms),
                std::mem::size_of::<FrameUniforms>(),
                0,
            );
            enc.setBytes_length_atIndex(
                bytes_ptr(&params),
                std::mem::size_of::<SssSeparableParams>(),
                1,
            );
            enc.setTexture_atIndex(Some(in_tex), 0);
            enc.setTexture_atIndex(Some(depth_mtl), 1);
            enc.setTexture_atIndex(Some(nrm_mtl), 2);
            enc.setTexture_atIndex(Some(mask_mtl), 3);
            enc.setTexture_atIndex(Some(out_tex), 4);
            enc.setSamplerState_atIndex(Some(&samplers.linear_clamp), 0);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: ceil_div(plan.internal_extent.width as usize, 8),
                    height: ceil_div(plan.internal_extent.height as usize, 8),
                    depth: 1,
                },
                MTLSize {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            );
        }
        enc.endEncoding();
    }

    mark_tx_texture(gpu, sss.ping);
    mark_tx_texture(gpu, sss.pong);
    Ok(sss.pong)
}
