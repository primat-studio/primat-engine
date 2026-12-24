//! Vulkan 1.4 Auxiliary 1× Depth/Normal-Roughness/Velocity prepass and Separable-SSS Skin Mask pass.

use primat_gpu::vulkan_sys::vk;
use primat_gpu::{FrameTransaction, GpuError, TextureUsage, VulkanGpu};

use crate::abi::MAT_CLASS_UNLIT;
use crate::environment::EnvironmentAssets;
use crate::mesh_cache::MeshCache;
use crate::plan::FramePlan3d;
use crate::scene_cache::SceneState;
use crate::targets::ViewGpuTargets;
use crate::vulkan::descriptors::VulkanDescriptors;
use crate::vulkan::passes::{
    ViewTransientBuffers, allocate_scene_set0, allocate_scene_set1, draw_indexed_mesh_vk,
    mark_tx_texture, set_flipped_viewport_and_scissor,
};
use crate::vulkan::pipeline::{AuxPassKind, AuxPsoKey, RasterCullKey, VulkanPipelines, has_disp};

#[allow(clippy::too_many_arguments)]
pub fn encode_depth_velocity_pass(
    gpu: &mut VulkanGpu,
    tx: &FrameTransaction,
    pipelines: &VulkanPipelines,
    desc: &mut VulkanDescriptors,
    env: &EnvironmentAssets,
    meshes: &MeshCache,
    scene: &SceneState,
    transient: &ViewTransientBuffers,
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

    let slot = tx.slot();
    let cmd = tx.command_buffer();
    let ext = plan.internal_extent;

    gpu.transition_image(
        cmd,
        gbuf.aux_depth,
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    )?;
    gpu.transition_image(
        cmd,
        gbuf.normal_rough,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    )?;
    gpu.transition_image(
        cmd,
        gbuf.velocity,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    )?;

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

    let depth_view = gpu.vk_image_info(gbuf.aux_depth)?.default_view;
    let nrm_view = gpu.vk_image_info(gbuf.normal_rough)?.default_view;
    let vel_view = gpu.vk_image_info(gbuf.velocity)?.default_view;
    let std_mats_vk = gpu.vk_buffer(bufs.standard_mats)?;
    let unlit_mats_vk = gpu.vk_buffer(bufs.unlit_mats)?;
    let fiber_mats_vk = gpu.vk_buffer(bufs.fiber_mats)?;
    let dummy_aux_vk = gpu.vk_buffer(dummy_aux)?;
    let white_view = gpu.vk_image_info(env.dummy_white_rgba8)?.default_view;
    let normal_view = gpu.vk_image_info(env.dummy_flat_normal_rgba8)?.default_view;

    let color_atts = [
        vk::RenderingAttachmentInfo::default()
            .image_view(nrm_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.5, 1.0, 0.5, 1.0],
                },
            }),
        vk::RenderingAttachmentInfo::default()
            .image_view(vel_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                },
            }),
    ];
    let depth_att = vk::RenderingAttachmentInfo::default()
        .image_view(depth_view)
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
                width: ext.width,
                height: ext.height,
            },
        })
        .layer_count(1)
        .color_attachments(&color_atts)
        .depth_attachment(&depth_att);

    unsafe {
        gpu.vk_device().cmd_begin_rendering(cmd, &render_info);
    }
    set_flipped_viewport_and_scissor(gpu.vk_device(), cmd, ext);
    unsafe {
        gpu.vk_device().cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            desc.scene_pipeline_layout,
            0,
            &[set0],
            &[],
        );
    }

    let mut draw_calls = 0u32;
    let mut triangles = 0u64;

    let pass_res: Result<(), GpuError> = (|| {
        let mut last_pso = vk::Pipeline::null();

        for item in &plan.opaque_draws {
            let Some(mesh) = meshes.get(item.mesh_id) else {
                continue;
            };
            let (kind, mat_vk, albedo_view) = if item.alpha_masked {
                if item.material_class == MAT_CLASS_UNLIT {
                    let tex_opt = scene.materials.unlit_texture_set(item.material_slot_index).color;
                    let v = match tex_opt {
                        Some(vid) => gpu.vk_view_info(vid, TextureUsage::SAMPLED)?.view,
                        None => white_view,
                    };
                    (AuxPassKind::DepthVelocityMaskedUnlit, unlit_mats_vk, v)
                } else {
                    let tex_opt = scene
                        .materials
                        .standard_texture_set(item.material_slot_index)
                        .albedo;
                    let v = match tex_opt {
                        Some(vid) => gpu.vk_view_info(vid, TextureUsage::SAMPLED)?.view,
                        None => white_view,
                    };
                    (AuxPassKind::DepthVelocityMaskedStandard, std_mats_vk, v)
                }
            } else {
                (
                    AuxPassKind::DepthVelocityOpaque {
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
            let prev_vb_id = if !plan.static_taa_step
                && mesh.updated_in_tx == tx.tx_id()
                && mesh.updated_in_serial == tx.serial()
            {
                mesh.prev_base_vb.unwrap_or(mesh.base_vb)
            } else {
                mesh.base_vb
            };
            let prev_vk = gpu.vk_buffer(prev_vb_id)?;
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
                prev_vk,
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

        for item in &plan.masked_fiber_draws {
            let Some(mesh) = meshes.get(item.mesh_id) else {
                continue;
            };
            let pso = pipelines.aux_pso(AuxPsoKey {
                kind: AuxPassKind::DepthVelocityFiber,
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
            let prev_vb_id = if !plan.static_taa_step
                && mesh.updated_in_tx == tx.tx_id()
                && mesh.updated_in_serial == tx.serial()
            {
                mesh.prev_base_vb.unwrap_or(mesh.base_vb)
            } else {
                mesh.base_vb
            };
            let prev_vk = gpu.vk_buffer(prev_vb_id)?;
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
                prev_vk,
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
    pass_res?;

    gpu.transition_image(
        cmd,
        gbuf.normal_rough,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;
    gpu.transition_image(
        cmd,
        gbuf.velocity,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;
    if !plan.run_skin_mask || plan.skin_mask_draws.is_empty() {
        gpu.transition_image(
            cmd,
            gbuf.aux_depth,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )?;
    }

    mark_tx_texture(gpu, gbuf.aux_depth);
    mark_tx_texture(gpu, gbuf.normal_rough);
    mark_tx_texture(gpu, gbuf.velocity);
    Ok((draw_calls, triangles))
}

#[allow(clippy::too_many_arguments)]
pub fn encode_skin_mask_pass(
    gpu: &mut VulkanGpu,
    tx: &FrameTransaction,
    pipelines: &VulkanPipelines,
    desc: &mut VulkanDescriptors,
    env: &EnvironmentAssets,
    meshes: &MeshCache,
    scene: &SceneState,
    transient: &ViewTransientBuffers,
    targets: &ViewGpuTargets,
    plan: &FramePlan3d,
) -> Result<u32, GpuError> {
    let (Some(gbuf), Some(sm)) = (targets.aux_gbuf.as_ref(), targets.skin_mask.as_ref()) else {
        return Ok(0);
    };
    let Some(ref bufs) = scene.gpu_buffers else {
        return Ok(0);
    };
    let cmd = tx.command_buffer();
    if plan.skin_mask_draws.is_empty() {
        gpu.transition_image(cmd, sm.mask, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        gpu.transition_image(
            cmd,
            gbuf.aux_depth,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )?;
        return Ok(0);
    }
    let dummy_aux = meshes
        .dummy_aux_buffer()
        .ok_or_else(|| GpuError::Backend("missing dummy aux buffer".into()))?;

    let slot = tx.slot();
    let ext = plan.internal_extent;

    gpu.transition_image(cmd, sm.mask, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
    gpu.transition_image(
        cmd,
        gbuf.aux_depth,
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    )?;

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

    let mask_view = gpu.vk_image_info(sm.mask)?.default_view;
    let depth_view = gpu.vk_image_info(gbuf.aux_depth)?.default_view;
    let std_mats_vk = gpu.vk_buffer(bufs.standard_mats)?;
    let dummy_aux_vk = gpu.vk_buffer(dummy_aux)?;
    let white_view = gpu.vk_image_info(env.dummy_white_rgba8)?.default_view;
    let normal_view = gpu.vk_image_info(env.dummy_flat_normal_rgba8)?.default_view;

    let color_att = [vk::RenderingAttachmentInfo::default()
        .image_view(mask_view)
        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .clear_value(vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 0.0],
            },
        })];
    let depth_att = vk::RenderingAttachmentInfo::default()
        .image_view(depth_view)
        .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
        .load_op(vk::AttachmentLoadOp::LOAD)
        .store_op(vk::AttachmentStoreOp::STORE);
    let render_info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: ext.width,
                height: ext.height,
            },
        })
        .layer_count(1)
        .color_attachments(&color_att)
        .depth_attachment(&depth_att);

    unsafe {
        gpu.vk_device().cmd_begin_rendering(cmd, &render_info);
    }
    set_flipped_viewport_and_scissor(gpu.vk_device(), cmd, ext);
    unsafe {
        gpu.vk_device().cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            desc.scene_pipeline_layout,
            0,
            &[set0],
            &[],
        );
    }

    let mut draws = 0u32;
    let pass_res: Result<(), GpuError> = (|| {
        let mut last_pso = vk::Pipeline::null();
        for item in &plan.skin_mask_draws {
            let Some(mesh) = meshes.get(item.mesh_id) else {
                continue;
            };
            let pso = pipelines.aux_pso(AuxPsoKey {
                kind: AuxPassKind::SkinMask {
                    disp: has_disp(item.spec_bits),
                },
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
                std_mats_vk,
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
            draws += 1;
        }
        Ok(())
    })();

    unsafe {
        gpu.vk_device().cmd_end_rendering(cmd);
    }
    pass_res?;

    gpu.transition_image(cmd, sm.mask, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
    gpu.transition_image(
        cmd,
        gbuf.aux_depth,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;
    mark_tx_texture(gpu, sm.mask);
    Ok(draws)
}
