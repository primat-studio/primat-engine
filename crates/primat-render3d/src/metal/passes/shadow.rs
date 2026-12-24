//! Metal 3.1 Reversed-Z directional & spot shadow atlas pass encoder.

use primat_gpu::metal_sys::objc2::runtime::ProtocolObject;
use primat_gpu::metal_sys::objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCounterSampleBuffer, MTLLoadAction,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLStoreAction, MTLViewport,
};
use primat_gpu::{FrameTransaction, GpuError, MetalGpu, TextureId, TextureUsage};

use crate::abi::{
    MAT_CLASS_UNLIT, PartUniforms, R3D_FB_MATERIALS, R3D_FB_PART, R3D_FS_LINEAR_REPEAT,
    R3D_FT_ALBEDO_TEX, R3D_VB_AUX, R3D_VB_BASE, R3D_VB_PART, R3D_VB_SHADOW_PASS,
    R3D_VB_TISSUE_MATERIALS,
};
use crate::environment::EnvironmentAssets;
use crate::mesh_cache::MeshCache;
use crate::metal::passes::{bytes_ptr, draw_indexed_mesh, mark_tx_texture, set_cull_and_winding};
use crate::metal::pipeline::MetalPipelines;
use crate::metal::sampling::MetalSamplers;
use crate::metal::timing::{TS_SHADOW_END, TS_SHADOW_START, attach_render_pass_timestamps};
use crate::plan::FramePlan3d;
use crate::scene_cache::SceneState;

#[allow(clippy::too_many_arguments)]
pub fn encode_shadow_passes(
    gpu: &mut MetalGpu,
    tx: &FrameTransaction,
    pipelines: &MetalPipelines,
    samplers: &MetalSamplers,
    env: &EnvironmentAssets,
    meshes: &MeshCache,
    scene: &SceneState,
    plan: &FramePlan3d,
    shadow_atlas_tex: TextureId,
    sample_buf: Option<&ProtocolObject<dyn MTLCounterSampleBuffer>>,
) -> Result<(u32, u64), GpuError> {
    let Some(ref bufs) = scene.gpu_buffers else {
        return Ok((0, 0));
    };
    let dummy_aux = meshes
        .dummy_aux_buffer()
        .ok_or_else(|| GpuError::Backend("missing dummy aux buffer".into()))?;
    let shadow_mtl = gpu.mtl_texture(shadow_atlas_tex)?;
    let std_mats_mtl = gpu.mtl_buffer(bufs.standard_mats)?;
    let unlit_mats_mtl = gpu.mtl_buffer(bufs.unlit_mats)?;
    let tissue_mats_mtl = gpu.mtl_buffer(bufs.tissue_mats)?;
    let fiber_mats_mtl = gpu.mtl_buffer(bufs.fiber_mats)?;
    let dummy_aux_mtl = gpu.mtl_buffer(dummy_aux)?;
    let white_mtl = gpu.mtl_texture(env.dummy_white_rgba8)?;

    let mut draw_calls = 0u32;
    let mut triangles = 0u64;
    let map_sz = plan.shadow_map_size as f64;
    let job_count = plan.packed_lights.shadow_jobs.len();

    let has_fragment_shadow = !plan.shadow_casters_fiber.is_empty()
        || plan.shadow_casters_opaque.iter().any(|it| it.alpha_masked);

    for (job_idx, job) in plan.packed_lights.shadow_jobs.iter().enumerate() {
        let rpd = MTLRenderPassDescriptor::new();
        let d_att = rpd.depthAttachment();
        d_att.setTexture(Some(shadow_mtl));
        d_att.setSlice(job.slice);
        d_att.setLoadAction(MTLLoadAction::Clear);
        d_att.setStoreAction(MTLStoreAction::Store);
        d_att.setClearDepth(0.0);

        attach_render_pass_timestamps(
            &rpd,
            sample_buf,
            (job_idx == 0).then_some(TS_SHADOW_START),
            (job_idx + 1 == job_count).then_some(TS_SHADOW_END),
            !has_fragment_shadow,
        );

        let enc = tx
            .command_buffer()
            .renderCommandEncoderWithDescriptor(&rpd)
            .ok_or_else(|| GpuError::Backend("failed creating shadow render encoder".into()))?;
        let job_res: Result<(), GpuError> = (|| {
            enc.setViewport(MTLViewport {
                originX: 0.0,
                originY: 0.0,
                width: map_sz,
                height: map_sz,
                znear: 0.0,
                zfar: 1.0,
            });
            enc.setDepthStencilState(Some(&pipelines.depth_write_ge));
            unsafe {
                enc.setVertexBytes_length_atIndex(
                    bytes_ptr(&job.pass_uniforms),
                    std::mem::size_of_val(&job.pass_uniforms),
                    R3D_VB_SHADOW_PASS,
                );
                enc.setVertexBuffer_offset_atIndex(
                    Some(tissue_mats_mtl),
                    0,
                    R3D_VB_TISSUE_MATERIALS,
                );
                enc.setFragmentSamplerState_atIndex(
                    Some(&samplers.linear_repeat),
                    R3D_FS_LINEAR_REPEAT,
                );
            }

            if !plan.shadow_casters_opaque.is_empty() {
                for item in &plan.shadow_casters_opaque {
                    let Some(mesh) = meshes.get(item.mesh_id) else {
                        continue;
                    };
                    let pso = if item.alpha_masked {
                        if item.material_class == MAT_CLASS_UNLIT {
                            &*pipelines.shadow_masked_unlit
                        } else {
                            &*pipelines.shadow_masked_standard
                        }
                    } else {
                        pipelines.shadow_opaque_pso(item.spec_bits)
                    };
                    enc.setRenderPipelineState(pso);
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
                        if item.alpha_masked {
                            let (frag_mats, albedo_view) = if item.material_class == MAT_CLASS_UNLIT
                            {
                                (
                                    unlit_mats_mtl,
                                    scene.materials.unlit_texture_set(item.material_slot_index).color,
                                )
                            } else {
                                (
                                    std_mats_mtl,
                                    scene
                                        .materials
                                        .standard_texture_set(item.material_slot_index)
                                        .albedo,
                                )
                            };
                            let albedo_mtl = match albedo_view {
                                Some(v) => gpu.mtl_texture_for_view(v, TextureUsage::SAMPLED)?,
                                None => white_mtl,
                            };
                            enc.setFragmentBuffer_offset_atIndex(
                                Some(frag_mats),
                                0,
                                R3D_FB_MATERIALS,
                            );
                            enc.setFragmentBytes_length_atIndex(
                                bytes_ptr(&item.uniforms),
                                std::mem::size_of::<PartUniforms>(),
                                R3D_FB_PART,
                            );
                            enc.setFragmentTexture_atIndex(Some(albedo_mtl), R3D_FT_ALBEDO_TEX);
                        }
                        draw_indexed_mesh(&enc, mesh.index_count, mesh.index_type, ib_mtl);
                    }
                    draw_calls += 1;
                    triangles += mesh.triangle_count();
                }
            }

            if !plan.shadow_casters_fiber.is_empty() {
                enc.setRenderPipelineState(&pipelines.shadow_fiber);
                unsafe {
                    enc.setFragmentBuffer_offset_atIndex(Some(fiber_mats_mtl), 0, R3D_FB_MATERIALS);
                    enc.setFragmentBytes_length_atIndex(
                        bytes_ptr(&job.pass_uniforms),
                        std::mem::size_of_val(&job.pass_uniforms),
                        R3D_VB_SHADOW_PASS,
                    );
                }
                for item in &plan.shadow_casters_fiber {
                    let Some(mesh) = meshes.get(item.mesh_id) else {
                        continue;
                    };
                    set_cull_and_winding(&enc, true, item.mirrored_winding);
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
        job_res?;
    }

    mark_tx_texture(gpu, shadow_atlas_tex);
    Ok((draw_calls, triangles))
}
