//! Vulkan 1.4 Reversed-Z directional & spot shadow atlas pass encoder.

use primat_gpu::vulkan_sys::vk;
use primat_gpu::{Extent2D, FrameTransaction, GpuError, TextureId, TextureUsage, VulkanGpu};

use crate::abi::MAT_CLASS_UNLIT;
use crate::environment::EnvironmentAssets;
use crate::mesh_cache::MeshCache;
use crate::plan::FramePlan3d;
use crate::scene_cache::SceneState;
use crate::vulkan::descriptors::VulkanDescriptors;
use crate::vulkan::passes::{
    ViewTransientBuffers, allocate_scene_set0, allocate_scene_set1, draw_indexed_mesh_vk,
    mark_tx_texture, set_flipped_viewport_and_scissor,
};
use crate::vulkan::pipeline::{AuxPassKind, AuxPsoKey, RasterCullKey, VulkanPipelines, has_disp};
use crate::vulkan::timing::{ActiveTimestampRecorder, TS_SHADOW_END, TS_SHADOW_START};

#[allow(clippy::too_many_arguments)]
pub fn encode_shadow_passes(
    gpu: &mut VulkanGpu,
    tx: &FrameTransaction,
    pipelines: &VulkanPipelines,
    desc: &mut VulkanDescriptors,
    env: &EnvironmentAssets,
    meshes: &MeshCache,
    scene: &SceneState,
    transient: &ViewTransientBuffers,
    plan: &FramePlan3d,
    shadow_atlas_tex: TextureId,
    ts_rec: Option<&ActiveTimestampRecorder<'_>>,
) -> Result<(u32, u64), GpuError> {
    let Some(ref bufs) = scene.gpu_buffers else {
        return Ok((0, 0));
    };
    let dummy_aux = meshes
        .dummy_aux_buffer()
        .ok_or_else(|| GpuError::Backend("missing dummy aux buffer".into()))?;

    let slot = tx.slot();
    let cmd = tx.command_buffer();
    let map_ext = Extent2D::new(plan.shadow_map_size, plan.shadow_map_size);

    let set0 = allocate_scene_set0(
        gpu,
        desc,
        slot,
        transient,
        bufs.tissue_mats,
        env,
        env.studio_ibl_cube,
        env.dummy_shadow_array,
        env.dummy_screen_ao,
    )?;

    let std_mats_vk = gpu.vk_buffer(bufs.standard_mats)?;
    let unlit_mats_vk = gpu.vk_buffer(bufs.unlit_mats)?;
    let fiber_mats_vk = gpu.vk_buffer(bufs.fiber_mats)?;
    let dummy_aux_vk = gpu.vk_buffer(dummy_aux)?;
    let white_view = gpu.vk_image_info(env.dummy_white_rgba8)?.default_view;
    let normal_view = gpu.vk_image_info(env.dummy_flat_normal_rgba8)?.default_view;

    if let Some(ts) = ts_rec {
        ts.write_start(cmd, TS_SHADOW_START);
    }

    let mut draw_calls = 0u32;
    let mut triangles = 0u64;

    for job in &plan.packed_lights.shadow_jobs {
        let slice = job.slice as u32;
        gpu.transition_image_subresource(
            cmd,
            shadow_atlas_tex,
            0,
            1,
            slice,
            1,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        )?;
        let slice_view = gpu.create_vk_mip_slice_view(shadow_atlas_tex, 0, slice)?;

        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(slice_view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0,
                },
            });
        let render_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: map_ext.width,
                    height: map_ext.height,
                },
            })
            .layer_count(1)
            .depth_attachment(&depth_att);

        unsafe {
            gpu.vk_device().cmd_begin_rendering(cmd, &render_info);
        }
        set_flipped_viewport_and_scissor(gpu.vk_device(), cmd, map_ext);
        unsafe {
            gpu.vk_device().cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                desc.scene_pipeline_layout,
                0,
                &[set0],
                &[],
            );
            gpu.vk_device().cmd_push_constants(
                cmd,
                desc.scene_pipeline_layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&job.pass_uniforms),
            );
        }

        let job_res: Result<(), GpuError> = (|| {
            let mut last_pso = vk::Pipeline::null();

            for item in &plan.shadow_casters_opaque {
                let Some(mesh) = meshes.get(item.mesh_id) else {
                    continue;
                };
                let (kind, mat_vk, albedo_view) = if item.alpha_masked {
                    if item.material_class == MAT_CLASS_UNLIT {
                        let tex_opt = scene.materials.unlit_texture_set(item.material_slot_index).color;
                        let v = match tex_opt {
                            Some(vid) => {
                                let vinfo = gpu.vk_view_info(vid, TextureUsage::SAMPLED)?;
                                vinfo.view
                            }
                            None => white_view,
                        };
                        (AuxPassKind::ShadowMaskedUnlit, unlit_mats_vk, v)
                    } else {
                        let tex_opt = scene
                            .materials
                            .standard_texture_set(item.material_slot_index)
                            .albedo;
                        let v = match tex_opt {
                            Some(vid) => gpu.vk_view_info(vid, TextureUsage::SAMPLED)?.view,
                            None => white_view,
                        };
                        (AuxPassKind::ShadowMaskedStandard, std_mats_vk, v)
                    }
                } else {
                    (
                        AuxPassKind::ShadowOpaque {
                            disp: has_disp(item.spec_bits),
                        },
                        std_mats_vk,
                        white_view,
                    )
                };

                let pso = pipelines.aux_pso(AuxPsoKey {
                    kind,
                    cull: RasterCullKey::from_item(item),
                });
                if pso != last_pso {
                    unsafe {
                        gpu.vk_device()
                            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pso);
                    }
                    last_pso = pso;
                }

                let base_vk = gpu.vk_buffer(mesh.base_vb)?;
                let aux_vk = match mesh.aux_vb {
                    Some(id) => gpu.vk_buffer(id)?,
                    None => dummy_aux_vk,
                };
                let ib_vk = gpu.vk_buffer(mesh.ib)?;
                let set1 = allocate_scene_set1(
                    gpu,
                    desc,
                    slot,
                    &item.uniforms,
                    base_vk,
                    aux_vk,
                    base_vk,
                    mat_vk,
                    albedo_view,
                    normal_view,
                    white_view,
                    white_view,
                )?;
                unsafe {
                    gpu.vk_device().cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        desc.scene_pipeline_layout,
                        1,
                        &[set1],
                        &[],
                    );
                    draw_indexed_mesh_vk(
                        gpu.vk_device(),
                        cmd,
                        mesh.index_count,
                        mesh.index_type,
                        ib_vk,
                    );
                }
                draw_calls += 1;
                triangles += mesh.triangle_count();
            }

            for item in &plan.shadow_casters_fiber {
                let Some(mesh) = meshes.get(item.mesh_id) else {
                    continue;
                };
                let pso = pipelines.aux_pso(AuxPsoKey {
                    kind: AuxPassKind::ShadowFiber,
                    cull: RasterCullKey::fiber(item),
                });
                if pso != last_pso {
                    unsafe {
                        gpu.vk_device()
                            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pso);
                    }
                    last_pso = pso;
                }
                let base_vk = gpu.vk_buffer(mesh.base_vb)?;
                let aux_vk = match mesh.aux_vb {
                    Some(id) => gpu.vk_buffer(id)?,
                    None => dummy_aux_vk,
                };
                let ib_vk = gpu.vk_buffer(mesh.ib)?;
                let set1 = allocate_scene_set1(
                    gpu,
                    desc,
                    slot,
                    &item.uniforms,
                    base_vk,
                    aux_vk,
                    base_vk,
                    fiber_mats_vk,
                    white_view,
                    normal_view,
                    white_view,
                    white_view,
                )?;
                unsafe {
                    gpu.vk_device().cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        desc.scene_pipeline_layout,
                        1,
                        &[set1],
                        &[],
                    );
                    draw_indexed_mesh_vk(
                        gpu.vk_device(),
                        cmd,
                        mesh.index_count,
                        mesh.index_type,
                        ib_vk,
                    );
                }
                draw_calls += 1;
                triangles += mesh.triangle_count();
            }

            Ok(())
        })();

        unsafe {
            gpu.vk_device().cmd_end_rendering(cmd);
        }
        job_res?;
    }

    // Transition ALL slices of shadow_atlas_tex (including unused array slices) to SHADER_READ_ONLY_OPTIMAL!
    gpu.transition_image(cmd, shadow_atlas_tex, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;

    if let Some(ts) = ts_rec {
        ts.write_end(cmd, TS_SHADOW_END);
    }

    mark_tx_texture(gpu, shadow_atlas_tex);
    Ok((draw_calls, triangles))
}
