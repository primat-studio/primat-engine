//! Metal 3.1 Post-FX passes: 8-Sample Halton(2,3) TAA, 5-Mip Karis/Tent Bloom, Half-Res DoF,
//! and Final Post-Tonemap (`BGRA8Unorm_sRGB`).

use primat_gpu::metal_sys::objc2::runtime::ProtocolObject;
use primat_gpu::metal_sys::objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLCounterSampleBuffer, MTLCullMode, MTLLoadAction, MTLOrigin, MTLPrimitiveType,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLSize, MTLStoreAction, MTLTexture,
};
use primat_gpu::{FrameTransaction, GpuError, MetalGpu, TextureId};

use crate::abi::{BloomParams, DofParams, FrameUniforms, TaaParams};
use crate::environment::EnvironmentAssets;
use crate::metal::passes::{bytes_ptr, ceil_div, mark_tx_texture, set_viewport_extent};
use crate::metal::pipeline::MetalPipelines;
use crate::metal::sampling::MetalSamplers;
use crate::metal::timing::{
    TS_POST_END, TS_POST_START, attach_render_pass_timestamps, begin_compute_encoder_timed,
};
use crate::plan::FramePlan3d;
use crate::targets::ViewGpuTargets;

#[allow(clippy::too_many_arguments)]
pub fn encode_taa_pass(
    gpu: &mut MetalGpu,
    tx: &FrameTransaction,
    pipelines: &MetalPipelines,
    samplers: &MetalSamplers,
    targets: &mut ViewGpuTargets,
    plan: &FramePlan3d,
    curr_hdr: TextureId,
    reset_history: bool,
) -> Result<TextureId, GpuError> {
    let (Some(gbuf), Some(taa)) = (targets.aux_gbuf.as_ref(), targets.taa.as_mut()) else {
        return Ok(curr_hdr);
    };

    let write_idx = taa.write_idx;
    let read_idx = 1 - write_idx;
    let effective_reset = reset_history || !taa.has_valid_history;
    let dst_history_id = taa.history[write_idx];
    let prev_history_id = taa.history[read_idx];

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
        let curr_mtl = gpu.mtl_texture(curr_hdr)?;
        let prev_hist_mtl = gpu.mtl_texture(prev_history_id)?;
        let vel_mtl = gpu.mtl_texture(gbuf.velocity)?;
        let curr_d_mtl = gpu.mtl_texture(gbuf.aux_depth)?;
        let prev_d_mtl = gpu.mtl_texture(taa.prev_depth)?;
        let curr_n_mtl = gpu.mtl_texture(gbuf.normal_rough)?;
        let prev_n_mtl = gpu.mtl_texture(taa.prev_normal_rough)?;
        let dst_hist_mtl = gpu.mtl_texture(dst_history_id)?;

        let enc = tx
            .command_buffer()
            .computeCommandEncoder()
            .ok_or_else(|| GpuError::Backend("failed creating cs_taa encoder".into()))?;
        enc.setComputePipelineState(&pipelines.cs_taa);
        unsafe {
            enc.setBytes_length_atIndex(
                bytes_ptr(&plan.frame_uniforms),
                std::mem::size_of::<FrameUniforms>(),
                0,
            );
            enc.setBytes_length_atIndex(
                bytes_ptr(&taa_params),
                std::mem::size_of::<TaaParams>(),
                1,
            );
            enc.setTexture_atIndex(Some(curr_mtl), 0);
            enc.setTexture_atIndex(Some(prev_hist_mtl), 1);
            enc.setTexture_atIndex(Some(vel_mtl), 2);
            enc.setTexture_atIndex(Some(curr_d_mtl), 3);
            enc.setTexture_atIndex(Some(prev_d_mtl), 4);
            enc.setTexture_atIndex(Some(curr_n_mtl), 5);
            enc.setTexture_atIndex(Some(prev_n_mtl), 6);
            enc.setTexture_atIndex(Some(dst_hist_mtl), 7);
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

    {
        let curr_d_mtl = gpu.mtl_texture(gbuf.aux_depth)?;
        let prev_d_mtl = gpu.mtl_texture(taa.prev_depth)?;
        let curr_n_mtl = gpu.mtl_texture(gbuf.normal_rough)?;
        let prev_n_mtl = gpu.mtl_texture(taa.prev_normal_rough)?;

        let blit = tx
            .command_buffer()
            .blitCommandEncoder()
            .ok_or_else(|| GpuError::Backend("failed creating TAA history copy blit encoder".into()))?;
        let zero = MTLOrigin { x: 0, y: 0, z: 0 };
        let size = MTLSize {
            width: plan.internal_extent.width as usize,
            height: plan.internal_extent.height as usize,
            depth: 1,
        };
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                curr_d_mtl, 0, 0, zero, size, prev_d_mtl, 0, 0, zero,
            );
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                curr_n_mtl, 0, 0, zero, size, prev_n_mtl, 0, 0, zero,
            );
        }
        blit.endEncoding();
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
    gpu: &mut MetalGpu,
    tx: &FrameTransaction,
    pipelines: &MetalPipelines,
    samplers: &MetalSamplers,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
    scene_hdr: TextureId,
    post_ts_started: &mut bool,
    sample_buf: Option<&ProtocolObject<dyn MTLCounterSampleBuffer>>,
) -> Result<Option<TextureId>, GpuError> {
    let Some(ref bloom) = targets.bloom else {
        return Ok(None);
    };
    if bloom.down.len() < 5 || bloom.up.len() < 4 {
        return Ok(None);
    }

    let thresh = plan.frame_uniforms.post_params3[0];
    let knee = plan.frame_uniforms.post_params3[1];
    let hclamp = plan.frame_uniforms.post_params3[2];

    let mut src_id = scene_hdr;
    for lvl in 0..5usize {
        let dst_id = bloom.down[lvl];
        let src_mtl = gpu.mtl_texture(src_id)?;
        let dst_mtl = gpu.mtl_texture(dst_id)?;
        let sw = src_mtl.width().max(1) as f32;
        let sh = src_mtl.height().max(1) as f32;
        let dw = dst_mtl.width();
        let dh = dst_mtl.height();

        let params = BloomParams {
            texel_threshold_knee: [1.0 / sw, 1.0 / sh, thresh, knee],
            radius_clamp_mip: [1.0, hclamp, lvl as f32, if lvl == 0 { 1.0 } else { 0.0 }],
        };
        let ts_start = if !*post_ts_started && lvl == 0 {
            *post_ts_started = true;
            Some(TS_POST_START)
        } else {
            None
        };
        let enc = begin_compute_encoder_timed(tx.command_buffer(), sample_buf, ts_start, None)
            .ok_or_else(|| GpuError::Backend("failed creating bloom downsample encoder".into()))?;
        enc.setComputePipelineState(&pipelines.cs_bloom_downsample);
        unsafe {
            enc.setBytes_length_atIndex(
                bytes_ptr(&params),
                std::mem::size_of::<BloomParams>(),
                0,
            );
            enc.setTexture_atIndex(Some(src_mtl), 0);
            enc.setTexture_atIndex(Some(dst_mtl), 1);
            enc.setSamplerState_atIndex(Some(&samplers.linear_clamp), 0);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: ceil_div(dw, 8),
                    height: ceil_div(dh, 8),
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
        mark_tx_texture(gpu, dst_id);
        src_id = dst_id;
    }

    let mut smaller_id = bloom.down[4];
    for lvl in (0..4usize).rev() {
        let current_id = bloom.down[lvl];
        let dst_id = bloom.up[lvl];
        let smaller_mtl = gpu.mtl_texture(smaller_id)?;
        let current_mtl = gpu.mtl_texture(current_id)?;
        let dst_mtl = gpu.mtl_texture(dst_id)?;
        let sw = smaller_mtl.width().max(1) as f32;
        let sh = smaller_mtl.height().max(1) as f32;
        let dw = dst_mtl.width();
        let dh = dst_mtl.height();

        let params = BloomParams {
            texel_threshold_knee: [1.0 / sw, 1.0 / sh, 0.0, 0.0],
            radius_clamp_mip: [1.0, hclamp, lvl as f32, 0.0],
        };
        let enc = tx
            .command_buffer()
            .computeCommandEncoder()
            .ok_or_else(|| GpuError::Backend("failed creating bloom upsample encoder".into()))?;
        enc.setComputePipelineState(&pipelines.cs_bloom_upsample);
        unsafe {
            enc.setBytes_length_atIndex(
                bytes_ptr(&params),
                std::mem::size_of::<BloomParams>(),
                0,
            );
            enc.setTexture_atIndex(Some(smaller_mtl), 0);
            enc.setTexture_atIndex(Some(current_mtl), 1);
            enc.setTexture_atIndex(Some(dst_mtl), 2);
            enc.setSamplerState_atIndex(Some(&samplers.linear_clamp), 0);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: ceil_div(dw, 8),
                    height: ceil_div(dh, 8),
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
        mark_tx_texture(gpu, dst_id);
        smaller_id = dst_id;
    }

    Ok(Some(bloom.up[0]))
}

#[allow(clippy::too_many_arguments)]
pub fn encode_dof_passes(
    gpu: &mut MetalGpu,
    tx: &FrameTransaction,
    pipelines: &MetalPipelines,
    samplers: &MetalSamplers,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
    scene_hdr: TextureId,
    post_ts_started: &mut bool,
    sample_buf: Option<&ProtocolObject<dyn MTLCounterSampleBuffer>>,
) -> Result<Option<TextureId>, GpuError> {
    let Some(ref dof) = targets.dof else {
        return Ok(None);
    };
    let depth_id = targets
        .aux_gbuf
        .as_ref()
        .map(|g| g.aux_depth)
        .unwrap_or(targets.main_depth);

    let src_mtl = gpu.mtl_texture(scene_hdr)?;
    let depth_mtl = gpu.mtl_texture(depth_id)?;
    let coc_mtl = gpu.mtl_texture(dof.coc)?;
    let out_mtl = gpu.mtl_texture(dof.out)?;

    let w = coc_mtl.width();
    let h = coc_mtl.height();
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

    {
        let ts_start = if !*post_ts_started {
            *post_ts_started = true;
            Some(TS_POST_START)
        } else {
            None
        };
        let enc = begin_compute_encoder_timed(tx.command_buffer(), sample_buf, ts_start, None)
            .ok_or_else(|| GpuError::Backend("failed creating cs_dof_coc encoder".into()))?;
        enc.setComputePipelineState(&pipelines.cs_dof_coc);
        unsafe {
            enc.setBytes_length_atIndex(
                bytes_ptr(&plan.frame_uniforms),
                std::mem::size_of::<FrameUniforms>(),
                0,
            );
            enc.setBytes_length_atIndex(
                bytes_ptr(&dof_params),
                std::mem::size_of::<DofParams>(),
                1,
            );
            enc.setTexture_atIndex(Some(src_mtl), 0);
            enc.setTexture_atIndex(Some(depth_mtl), 1);
            enc.setTexture_atIndex(Some(coc_mtl), 2);
            enc.setSamplerState_atIndex(Some(&samplers.linear_clamp), 0);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: ceil_div(w, 8),
                    height: ceil_div(h, 8),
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
        let enc = tx
            .command_buffer()
            .computeCommandEncoder()
            .ok_or_else(|| GpuError::Backend("failed creating cs_dof_gather encoder".into()))?;
        enc.setComputePipelineState(&pipelines.cs_dof_gather);
        unsafe {
            enc.setBytes_length_atIndex(
                bytes_ptr(&dof_params),
                std::mem::size_of::<DofParams>(),
                0,
            );
            enc.setTexture_atIndex(Some(coc_mtl), 0);
            enc.setTexture_atIndex(Some(out_mtl), 1);
            enc.setSamplerState_atIndex(Some(&samplers.linear_clamp), 0);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: ceil_div(w, 8),
                    height: ceil_div(h, 8),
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

    mark_tx_texture(gpu, dof.coc);
    mark_tx_texture(gpu, dof.out);
    Ok(Some(dof.out))
}

#[allow(clippy::too_many_arguments)]
pub fn encode_post_tonemap_pass(
    gpu: &mut MetalGpu,
    tx: &FrameTransaction,
    pipelines: &MetalPipelines,
    samplers: &MetalSamplers,
    env: &EnvironmentAssets,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
    scene_hdr: TextureId,
    bloom_tex: Option<TextureId>,
    dof_tex: Option<TextureId>,
    dst_sdr: TextureId,
    post_ts_started: &mut bool,
    sample_buf: Option<&ProtocolObject<dyn MTLCounterSampleBuffer>>,
) -> Result<(), GpuError> {
    let hdr_mtl = gpu.mtl_texture(scene_hdr)?;
    let bloom_mtl = gpu.mtl_texture(bloom_tex.unwrap_or(env.dummy_black_hdr))?;
    let dof_mtl = gpu.mtl_texture(dof_tex.unwrap_or(env.dummy_black_hdr))?;
    let vel_id = targets
        .aux_gbuf
        .as_ref()
        .map(|g| g.velocity)
        .unwrap_or(env.dummy_black_hdr);
    let vel_mtl = gpu.mtl_texture(vel_id)?;
    let dst_mtl = gpu.mtl_texture(dst_sdr)?;

    let rpd = MTLRenderPassDescriptor::new();
    unsafe {
        let c0 = rpd.colorAttachments().objectAtIndexedSubscript(0);
        c0.setTexture(Some(dst_mtl));
        c0.setLoadAction(MTLLoadAction::DontCare);
        c0.setStoreAction(MTLStoreAction::Store);
    }

    let ts_start = if !*post_ts_started {
        *post_ts_started = true;
        Some(TS_POST_START)
    } else {
        None
    };
    attach_render_pass_timestamps(&rpd, sample_buf, ts_start, Some(TS_POST_END), false);

    let enc = tx
        .command_buffer()
        .renderCommandEncoderWithDescriptor(&rpd)
        .ok_or_else(|| GpuError::Backend("failed creating post-tonemap encoder".into()))?;
    set_viewport_extent(&enc, plan.output_extent);
    enc.setRenderPipelineState(&pipelines.post_tonemap);
    enc.setDepthStencilState(Some(&pipelines.depth_disabled));
    enc.setCullMode(MTLCullMode::None);
    unsafe {
        enc.setFragmentBytes_length_atIndex(
            bytes_ptr(&plan.frame_uniforms),
            std::mem::size_of::<FrameUniforms>(),
            0,
        );
        enc.setFragmentTexture_atIndex(Some(hdr_mtl), 0);
        enc.setFragmentTexture_atIndex(Some(bloom_mtl), 1);
        enc.setFragmentTexture_atIndex(Some(dof_mtl), 2);
        enc.setFragmentTexture_atIndex(Some(vel_mtl), 3);
        enc.setFragmentSamplerState_atIndex(Some(&samplers.linear_clamp), 0);
        enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    }
    enc.endEncoding();

    mark_tx_texture(gpu, dst_sdr);
    Ok(())
}
