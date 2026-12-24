//! Metal 3.1 Auxiliary 1× Depth/Normal-Roughness/Velocity prepass and Separable-SSS Skin Mask pass.

use primat_gpu::metal_sys::objc2_metal::{
    MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLLoadAction, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLStoreAction,
};
use primat_gpu::{FrameTransaction, GpuError, MetalGpu, TextureUsage};

use crate::abi::{
    FrameUniforms, MAT_CLASS_UNLIT, PartUniforms, R3D_FB_FRAME, R3D_FB_MATERIALS, R3D_FB_PART,
    R3D_FS_LINEAR_REPEAT, R3D_FT_ALBEDO_TEX, R3D_VB_AUX, R3D_VB_BASE, R3D_VB_FRAME, R3D_VB_PART,
    R3D_VB_PREV_BASE, R3D_VB_TISSUE_MATERIALS,
};
use crate::environment::EnvironmentAssets;
use crate::mesh_cache::MeshCache;
use crate::metal::passes::{
    bytes_ptr, draw_indexed_mesh, mark_tx_texture, set_cull_and_winding, set_viewport_extent,
};
use crate::metal::pipeline::MetalPipelines;
use crate::metal::sampling::MetalSamplers;
use crate::plan::FramePlan3d;
use crate::scene_cache::SceneState;
use crate::targets::ViewGpuTargets;

#[allow(clippy::too_many_arguments)]
pub fn encode_depth_velocity_pass(
    gpu: &mut MetalGpu,
    tx: &FrameTransaction,
    pipelines: &MetalPipelines,
    samplers: &MetalSamplers,
    env: &EnvironmentAssets,
    meshes: &MeshCache,
    scene: &SceneState,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
) -> Result<(u32, u64), GpuError> {
    let Some(ref gbuf) = targets.aux_gbuf else {
        return Ok((0, 0));
    };
    let Some(ref bufs) = scene.gpu_buffers else {
        return Ok((0, 0));
    };
    let dummy_aux = meshes
        .dummy_aux_buffer()
        .ok_or_else(|| GpuError::Backend("missing dummy aux buffer".into()))?;

    let depth_mtl = gpu.mtl_texture(gbuf.aux_depth)?;
    let nrm_mtl = gpu.mtl_texture(gbuf.normal_rough)?;
    let vel_mtl = gpu.mtl_texture(gbuf.velocity)?;
    let std_mats_mtl = gpu.mtl_buffer(bufs.standard_mats)?;
    let unlit_mats_mtl = gpu.mtl_buffer(bufs.unlit_mats)?;
    let tissue_mats_mtl = gpu.mtl_buffer(bufs.tissue_mats)?;
    let fiber_mats_mtl = gpu.mtl_buffer(bufs.fiber_mats)?;
    let dummy_aux_mtl = gpu.mtl_buffer(dummy_aux)?;
    let white_mtl = gpu.mtl_texture(env.dummy_white_rgba8)?;

    let rpd = MTLRenderPassDescriptor::new();
    unsafe {
        let c0 = rpd.colorAttachments().objectAtIndexedSubscript(0);
        c0.setTexture(Some(nrm_mtl));
        c0.setLoadAction(MTLLoadAction::Clear);
        c0.setStoreAction(MTLStoreAction::Store);
        c0.setClearColor(MTLClearColor {
            red: 0.5,
            green: 1.0,
            blue: 0.5,
            alpha: 1.0,
        });

        let c1 = rpd.colorAttachments().objectAtIndexedSubscript(1);
        c1.setTexture(Some(vel_mtl));
        c1.setLoadAction(MTLLoadAction::Clear);
        c1.setStoreAction(MTLStoreAction::Store);
        c1.setClearColor(MTLClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 0.0,
        });
    }
    let d_att = rpd.depthAttachment();
    d_att.setTexture(Some(depth_mtl));
    d_att.setLoadAction(MTLLoadAction::Clear);
    d_att.setStoreAction(MTLStoreAction::Store);
    d_att.setClearDepth(0.0);

    let enc = tx
        .command_buffer()
        .renderCommandEncoderWithDescriptor(&rpd)
        .ok_or_else(|| GpuError::Backend("failed creating depth-velocity encoder".into()))?;

    let mut draw_calls = 0u32;
    let mut triangles = 0u64;

    let pass_res: Result<(), GpuError> = (|| {
        set_viewport_extent(&enc, plan.internal_extent);
        enc.setDepthStencilState(Some(&pipelines.depth_write_ge));
        unsafe {
            enc.setVertexBytes_length_atIndex(
                bytes_ptr(&plan.frame_uniforms),
                std::mem::size_of::<FrameUniforms>(),
                R3D_VB_FRAME,
            );
            enc.setVertexBuffer_offset_atIndex(
                Some(tissue_mats_mtl),
                0,
                R3D_VB_TISSUE_MATERIALS,
            );
            enc.setFragmentBytes_length_atIndex(
                bytes_ptr(&plan.frame_uniforms),
                std::mem::size_of::<FrameUniforms>(),
                R3D_FB_FRAME,
            );
            enc.setFragmentSamplerState_atIndex(
                Some(&samplers.linear_repeat),
                R3D_FS_LINEAR_REPEAT,
            );
        }

        for item in &plan.opaque_draws {
            let Some(mesh) = meshes.get(item.mesh_id) else {
                continue;
            };
            let (pso, frag_mats_mtl, masked_albedo) = if item.alpha_masked {
                let (p, fm, tex_opt) = if item.material_class == MAT_CLASS_UNLIT {
                    (
                        &*pipelines.depth_velocity_masked_unlit,
                        unlit_mats_mtl,
                        scene.materials.unlit_texture_set(item.material_slot_index).color,
                    )
                } else {
                    (
                        &*pipelines.depth_velocity_masked_standard,
                        std_mats_mtl,
                        scene
                            .materials
                            .standard_texture_set(item.material_slot_index)
                            .albedo,
                    )
                };
                let albedo_mtl = match tex_opt {
                    Some(v) => gpu.mtl_texture_for_view(v, TextureUsage::SAMPLED)?,
                    None => white_mtl,
                };
                (p, fm, Some(albedo_mtl))
            } else {
                (
                    pipelines.depth_velocity_opaque_pso(item.spec_bits),
                    std_mats_mtl,
                    None,
                )
            };
            enc.setRenderPipelineState(pso);
            set_cull_and_winding(&enc, item.double_sided, item.mirrored_winding);
            let base_mtl = gpu.mtl_buffer(mesh.base_vb)?;
            let prev_vb_id = if !plan.static_taa_step
                && mesh.updated_in_tx == tx.tx_id()
                && mesh.updated_in_serial == tx.serial()
            {
                mesh.prev_base_vb.unwrap_or(mesh.base_vb)
            } else {
                mesh.base_vb
            };
            let prev_mtl = gpu.mtl_buffer(prev_vb_id)?;
            let aux_mtl = match mesh.aux_vb {
                Some(id) => gpu.mtl_buffer(id)?,
                None => dummy_aux_mtl,
            };
            let ib_mtl = gpu.mtl_buffer(mesh.ib)?;
            unsafe {
                enc.setVertexBuffer_offset_atIndex(Some(base_mtl), 0, R3D_VB_BASE);
                enc.setVertexBuffer_offset_atIndex(Some(aux_mtl), 0, R3D_VB_AUX);
                enc.setVertexBuffer_offset_atIndex(Some(prev_mtl), 0, R3D_VB_PREV_BASE);
                enc.setVertexBytes_length_atIndex(
                    bytes_ptr(&item.uniforms),
                    std::mem::size_of::<PartUniforms>(),
                    R3D_VB_PART,
                );
                enc.setFragmentBuffer_offset_atIndex(Some(frag_mats_mtl), 0, R3D_FB_MATERIALS);
                enc.setFragmentBytes_length_atIndex(
                    bytes_ptr(&item.uniforms),
                    std::mem::size_of::<PartUniforms>(),
                    R3D_FB_PART,
                );
                if let Some(alb) = masked_albedo {
                    enc.setFragmentTexture_atIndex(Some(alb), R3D_FT_ALBEDO_TEX);
                }
                draw_indexed_mesh(&enc, mesh.index_count, mesh.index_type, ib_mtl);
            }
            draw_calls += 1;
            triangles += mesh.triangle_count();
        }

        if !plan.masked_fiber_draws.is_empty() {
            enc.setRenderPipelineState(&pipelines.depth_velocity_fiber);
            unsafe {
                enc.setFragmentBuffer_offset_atIndex(Some(fiber_mats_mtl), 0, R3D_FB_MATERIALS);
            }
            for item in &plan.masked_fiber_draws {
                let Some(mesh) = meshes.get(item.mesh_id) else {
                    continue;
                };
                set_cull_and_winding(&enc, true, item.mirrored_winding);
                let base_mtl = gpu.mtl_buffer(mesh.base_vb)?;
                let prev_vb_id = if !plan.static_taa_step
                    && mesh.updated_in_tx == tx.tx_id()
                    && mesh.updated_in_serial == tx.serial()
                {
                    mesh.prev_base_vb.unwrap_or(mesh.base_vb)
                } else {
                    mesh.base_vb
                };
                let prev_mtl = gpu.mtl_buffer(prev_vb_id)?;
                let aux_mtl = match mesh.aux_vb {
                    Some(id) => gpu.mtl_buffer(id)?,
                    None => dummy_aux_mtl,
                };
                let ib_mtl = gpu.mtl_buffer(mesh.ib)?;
                unsafe {
                    enc.setVertexBuffer_offset_atIndex(Some(base_mtl), 0, R3D_VB_BASE);
                    enc.setVertexBuffer_offset_atIndex(Some(aux_mtl), 0, R3D_VB_AUX);
                    enc.setVertexBuffer_offset_atIndex(Some(prev_mtl), 0, R3D_VB_PREV_BASE);
                    enc.setVertexBytes_length_atIndex(
                        bytes_ptr(&item.uniforms),
                        std::mem::size_of::<PartUniforms>(),
                        R3D_VB_PART,
                    );
                    enc.setFragmentBytes_length_atIndex(
                        bytes_ptr(&item.uniforms),
                        std::mem::size_of::<PartUniforms>(),
                        R3D_FB_PART,
                    );
                    draw_indexed_mesh(&enc, mesh.index_count, mesh.index_type, ib_mtl);
                }
                draw_calls += 1;
                triangles += mesh.triangle_count();
            }
        }
        Ok(())
    })();

    enc.endEncoding();
    pass_res?;
    mark_tx_texture(gpu, gbuf.aux_depth);
    mark_tx_texture(gpu, gbuf.normal_rough);
    mark_tx_texture(gpu, gbuf.velocity);
    Ok((draw_calls, triangles))
}

/// Optional Skin Mask Pass: writes `1.0` into `R8Unorm` `skin_mask` over visible `LayeredSurface`
/// and `ComposableTissue` pixels using `vs_forward_main` + `fs_skin_mask`.
#[allow(clippy::too_many_arguments)]
pub fn encode_skin_mask_pass(
    gpu: &mut MetalGpu,
    tx: &FrameTransaction,
    pipelines: &MetalPipelines,
    meshes: &MeshCache,
    scene: &SceneState,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
) -> Result<u32, GpuError> {
    let (Some(gbuf), Some(sm)) = (targets.aux_gbuf.as_ref(), targets.skin_mask.as_ref()) else {
        return Ok(0);
    };
    let Some(ref bufs) = scene.gpu_buffers else {
        return Ok(0);
    };
    if plan.skin_mask_draws.is_empty() {
        return Ok(0);
    }
    let dummy_aux = meshes
        .dummy_aux_buffer()
        .ok_or_else(|| GpuError::Backend("missing dummy aux buffer".into()))?;

    let mask_mtl = gpu.mtl_texture(sm.mask)?;
    let depth_mtl = gpu.mtl_texture(gbuf.aux_depth)?;
    let tissue_mats_mtl = gpu.mtl_buffer(bufs.tissue_mats)?;
    let dummy_aux_mtl = gpu.mtl_buffer(dummy_aux)?;

    let rpd = MTLRenderPassDescriptor::new();
    unsafe {
        let c0 = rpd.colorAttachments().objectAtIndexedSubscript(0);
        c0.setTexture(Some(mask_mtl));
        c0.setLoadAction(MTLLoadAction::Clear);
        c0.setStoreAction(MTLStoreAction::Store);
        c0.setClearColor(MTLClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 0.0,
        });
    }
    let d_att = rpd.depthAttachment();
    d_att.setTexture(Some(depth_mtl));
    d_att.setLoadAction(MTLLoadAction::Load);
    d_att.setStoreAction(MTLStoreAction::Store);

    let enc = tx
        .command_buffer()
        .renderCommandEncoderWithDescriptor(&rpd)
        .ok_or_else(|| GpuError::Backend("failed creating skin mask encoder".into()))?;

    let mut draws = 0u32;
    let pass_res: Result<(), GpuError> = (|| {
        set_viewport_extent(&enc, plan.internal_extent);
        enc.setDepthStencilState(Some(&pipelines.depth_read_ge));
        unsafe {
            enc.setVertexBytes_length_atIndex(
                bytes_ptr(&plan.frame_uniforms),
                std::mem::size_of::<FrameUniforms>(),
                R3D_VB_FRAME,
            );
            enc.setVertexBuffer_offset_atIndex(
                Some(tissue_mats_mtl),
                0,
                R3D_VB_TISSUE_MATERIALS,
            );
        }

        for item in &plan.skin_mask_draws {
            let Some(mesh) = meshes.get(item.mesh_id) else {
                continue;
            };
            enc.setRenderPipelineState(pipelines.skin_mask_pso(item.spec_bits));
            set_cull_and_winding(&enc, item.double_sided, item.mirrored_winding);
            let base_mtl = gpu.mtl_buffer(mesh.base_vb)?;
            let aux_mtl = match mesh.aux_vb {
                Some(id) => gpu.mtl_buffer(id)?,
                None => dummy_aux_mtl,
            };
            let ib_mtl = gpu.mtl_buffer(mesh.ib)?;

            unsafe {
                enc.setVertexBuffer_offset_atIndex(Some(base_mtl), 0, R3D_VB_BASE);
                enc.setVertexBuffer_offset_atIndex(Some(aux_mtl), 0, R3D_VB_AUX);
                enc.setVertexBytes_length_atIndex(
                    bytes_ptr(&item.uniforms),
                    std::mem::size_of::<PartUniforms>(),
                    R3D_VB_PART,
                );
                draw_indexed_mesh(&enc, mesh.index_count, mesh.index_type, ib_mtl);
            }
            draws += 1;
        }
        Ok(())
    })();

    enc.endEncoding();
    pass_res?;
    mark_tx_texture(gpu, sm.mask);
    Ok(draws)
}
