//! Vulkan 1.4 Forward PBR + 9-Class Compositional Material & Standalone Transparent pass encoders.

use primat_gpu::vulkan_sys::vk;
use primat_gpu::{BufferId, FrameTransaction, GpuError, TextureId, TextureUsage, VulkanGpu};

use crate::abi::{MAT_CLASS_FIBER, MAT_CLASS_STANDARD, MAT_CLASS_UNLIT};
use crate::environment::EnvironmentAssets;
use crate::mesh_cache::MeshCache;
use crate::plan::{FramePlan3d, PlannedDrawItem};
use crate::scene_cache::SceneState;
use crate::targets::ViewGpuTargets;
use crate::vulkan::descriptors::VulkanDescriptors;
use crate::vulkan::passes::{
    ViewTransientBuffers, allocate_scene_set0, allocate_scene_set1, draw_indexed_mesh_vk,
    mark_tx_texture, set_flipped_viewport_and_scissor,
};
use crate::vulkan::pipeline::{
    AuxPassKind, AuxPsoKey, FiberVkPsoKey, ForwardVkPsoKey, RasterCullKey, VulkanPipelines,
    has_disp,
};
use crate::vulkan::timing::{ActiveTimestampRecorder, TS_FORWARD_END, TS_FORWARD_START};

#[allow(clippy::too_many_arguments)]
pub fn encode_forward_pass(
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
    ibl_cube_tex: TextureId,
    shadow_map_tex: TextureId,
    clear_color: [f32; 4],
    draw_skybox: bool,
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
    let ext = plan.internal_extent;
    let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

    let screen_ao_id = if plan.has_screen_ao_pass() {
        targets
            .ao
            .as_ref()
            .map(|a| a.ao_contact_full)
            .unwrap_or(env.dummy_screen_ao)
    } else {
        env.dummy_screen_ao
    };

    // Ensure all sampled inputs (including custom material textures) are in SHADER_READ_ONLY_OPTIMAL
    gpu.transition_image(cmd, ibl_cube_tex, ro)?;
    gpu.transition_image(cmd, shadow_map_tex, ro)?;
    gpu.transition_image(cmd, screen_ao_id, ro)?;
    for view_id in scene.materials.referenced_texture_views() {
        let tex_id = gpu.vk_view_info(view_id, TextureUsage::SAMPLED)?.texture_id;
        gpu.transition_image(cmd, tex_id, ro)?;
    }

    let use_msaa =
        plan.msaa_samples > 1 && targets.msaa_color.is_some() && targets.msaa_depth.is_some();

    gpu.transition_image(
        cmd,
        targets.hdr_color,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    )?;
    if use_msaa {
        gpu.transition_image(
            cmd,
            targets.msaa_color.unwrap(),
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        )?;
        gpu.transition_image(
            cmd,
            targets.msaa_depth.unwrap(),
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        )?;
    } else {
        gpu.transition_image(
            cmd,
            targets.main_depth,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        )?;
    }

    let set0 = allocate_scene_set0(
        gpu,
        desc,
        slot,
        transient,
        bufs.tissue_mats,
        env,
        ibl_cube_tex,
        shadow_map_tex,
        screen_ao_id,
    )?;

    if let Some(ts) = ts_rec {
        ts.write_start(cmd, TS_FORWARD_START);
    }

    let eff_clear = if plan.run_overdraw {
        [0.0, 0.0, 0.0, 0.0]
    } else if plan.run_xray {
        [0.010, 0.014, 0.022, 1.0]
    } else if plan.run_wireframe {
        [0.018, 0.022, 0.030, 1.0]
    } else if plan.run_point_cloud {
        [0.016, 0.020, 0.028, 1.0]
    } else {
        clear_color
    };
    let hdr_view = gpu.vk_image_info(targets.hdr_color)?.default_view;
    let color_att = if use_msaa {
        let msaa_c_view = gpu.vk_image_info(targets.msaa_color.unwrap())?.default_view;
        [vk::RenderingAttachmentInfo::default()
            .image_view(msaa_c_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .resolve_mode(vk::ResolveModeFlags::AVERAGE)
            .resolve_image_view(hdr_view)
            .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue { float32: eff_clear },
            })]
    } else {
        [vk::RenderingAttachmentInfo::default()
            .image_view(hdr_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue { float32: eff_clear },
            })]
    };

    let depth_att = if use_msaa {
        let msaa_d_view = gpu.vk_image_info(targets.msaa_depth.unwrap())?.default_view;
        vk::RenderingAttachmentInfo::default()
            .image_view(msaa_d_view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0,
                },
            })
    } else {
        let main_d_view = gpu.vk_image_info(targets.main_depth)?.default_view;
        vk::RenderingAttachmentInfo::default()
            .image_view(main_d_view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0,
                },
            })
    };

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

    let active_samples = if use_msaa { plan.msaa_samples } else { 1 };
    let dummy_aux_vk = gpu.vk_buffer(dummy_aux)?;
    let mut draw_calls = 0u32;
    let mut triangles = 0u64;

    let pass_res: Result<(), GpuError> = (|| {
        let mut last_pso = vk::Pipeline::null();

        if plan.run_overdraw {
            for item in plan.opaque_draws.iter().chain(plan.transparent_draws.iter()) {
                let pso = pipelines.aux_pso(AuxPsoKey {
                    kind: AuxPassKind::OverdrawMain {
                        disp: has_disp(item.spec_bits),
                    },
                    cull: RasterCullKey::from_item(item),
                });
                let (dc, tris) = encode_single_forward_draw_vk(
                    gpu,
                    desc,
                    slot,
                    cmd,
                    pso,
                    &mut last_pso,
                    bufs.standard_mats,
                    dummy_aux_vk,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
            for item in &plan.masked_fiber_draws {
                let pso = pipelines.aux_pso(AuxPsoKey {
                    kind: AuxPassKind::OverdrawFiber,
                    cull: RasterCullKey::fiber(item),
                });
                let (dc, tris) = encode_single_forward_draw_vk(
                    gpu,
                    desc,
                    slot,
                    cmd,
                    pso,
                    &mut last_pso,
                    bufs.fiber_mats,
                    dummy_aux_vk,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
            return Ok(());
        }

        if plan.run_xray {
            for item in plan.opaque_draws.iter().chain(plan.transparent_draws.iter()) {
                let pso = pipelines.aux_pso(AuxPsoKey {
                    kind: AuxPassKind::XRayMain {
                        disp: has_disp(item.spec_bits),
                    },
                    cull: RasterCullKey::from_item(item),
                });
                let (dc, tris) = encode_single_forward_draw_vk(
                    gpu,
                    desc,
                    slot,
                    cmd,
                    pso,
                    &mut last_pso,
                    bufs.standard_mats,
                    dummy_aux_vk,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
            for item in &plan.masked_fiber_draws {
                let pso = pipelines.aux_pso(AuxPsoKey {
                    kind: AuxPassKind::XRayFiber,
                    cull: RasterCullKey::fiber(item),
                });
                let (dc, tris) = encode_single_forward_draw_vk(
                    gpu,
                    desc,
                    slot,
                    cmd,
                    pso,
                    &mut last_pso,
                    bufs.fiber_mats,
                    dummy_aux_vk,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
            return Ok(());
        }

        if plan.run_wireframe {
            let white_view = gpu.vk_image_info(env.dummy_white_rgba8)?.default_view;
            let flat_n_view = gpu.vk_image_info(env.dummy_flat_normal_rgba8)?.default_view;
            let mat_vk = gpu.vk_buffer(bufs.standard_mats)?;
            for item in plan.opaque_draws.iter().chain(plan.masked_fiber_draws.iter()) {
                let Some(mesh) = meshes.get(item.mesh_id) else {
                    continue;
                };
                if mesh.index_count == 0 {
                    continue;
                }
                let pso = pipelines.aux_pso(AuxPsoKey {
                    kind: AuxPassKind::WireframeMain {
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
                    ib_vk,
                    mat_vk,
                    white_view,
                    flat_n_view,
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
                    gpu.vk_device().cmd_draw(cmd, mesh.index_count, 1, 0, 0);
                }
                draw_calls += 1;
                triangles += mesh.triangle_count();
            }
            return Ok(());
        }

        if plan.run_point_cloud {
            for item in &plan.opaque_draws {
                let pso = pipelines.aux_pso(AuxPsoKey {
                    kind: AuxPassKind::PointCloudDepth {
                        disp: has_disp(item.spec_bits),
                    },
                    cull: RasterCullKey::from_item(item),
                });
                let (dc, tris) = encode_single_forward_draw_vk(
                    gpu,
                    desc,
                    slot,
                    cmd,
                    pso,
                    &mut last_pso,
                    bufs.standard_mats,
                    dummy_aux_vk,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
            let white_view = gpu.vk_image_info(env.dummy_white_rgba8)?.default_view;
            let flat_n_view = gpu.vk_image_info(env.dummy_flat_normal_rgba8)?.default_view;
            let mat_vk = gpu.vk_buffer(bufs.standard_mats)?;
            for item in plan.opaque_draws.iter().chain(plan.masked_fiber_draws.iter()) {
                let Some(mesh) = meshes.get(item.mesh_id) else {
                    continue;
                };
                let pt_count = if item.material_class == MAT_CLASS_FIBER {
                    mesh.vertex_count / 2
                } else {
                    mesh.vertex_count
                };
                if pt_count == 0 {
                    continue;
                }
                let pso = pipelines.aux_pso(AuxPsoKey {
                    kind: AuxPassKind::PointsMain {
                        disp: has_disp(item.spec_bits),
                    },
                    cull: RasterCullKey {
                        double_sided: true,
                        mirrored_winding: false,
                    },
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
                let set1 = allocate_scene_set1(
                    gpu,
                    desc,
                    slot,
                    &item.uniforms,
                    base_vk,
                    aux_vk,
                    base_vk,
                    mat_vk,
                    white_view,
                    flat_n_view,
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
                    gpu.vk_device().cmd_draw(cmd, pt_count * 6, 1, 0, 0);
                }
                draw_calls += 1;
                triangles += (pt_count as u64) * 2;
            }
            return Ok(());
        }

        if plan.run_clay {
            for item in &plan.opaque_draws {
                let pso = pipelines.aux_pso(AuxPsoKey {
                    kind: AuxPassKind::ClayMain {
                        sample_count: active_samples,
                        disp: has_disp(item.spec_bits),
                    },
                    cull: RasterCullKey::from_item(item),
                });
                let (dc, tris) = encode_single_forward_draw_vk(
                    gpu,
                    desc,
                    slot,
                    cmd,
                    pso,
                    &mut last_pso,
                    bufs.standard_mats,
                    dummy_aux_vk,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
            for item in &plan.masked_fiber_draws {
                let pso = pipelines.aux_pso(AuxPsoKey {
                    kind: AuxPassKind::ClayFiber {
                        sample_count: active_samples,
                    },
                    cull: RasterCullKey::fiber(item),
                });
                let (dc, tris) = encode_single_forward_draw_vk(
                    gpu,
                    desc,
                    slot,
                    cmd,
                    pso,
                    &mut last_pso,
                    bufs.fiber_mats,
                    dummy_aux_vk,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
            if draw_skybox {
                let sky_pso = pipelines.skybox_pso(active_samples);
                if sky_pso != last_pso {
                    unsafe {
                        gpu.vk_device()
                            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, sky_pso);
                    }
                    last_pso = sky_pso;
                }
                unsafe {
                    gpu.vk_device().cmd_draw(cmd, 3, 1, 0, 0);
                }
                draw_calls += 1;
                triangles += 1;
            }
            return Ok(());
        }

        // 1. Opaque bucket across all non-fiber material classes
        for item in &plan.opaque_draws {
            let pso = pipelines.forward_pso(ForwardVkPsoKey::for_opaque_item(item, active_samples));
            let mat_buf_id = bufs.buffer_for_class(item.material_class);
            let (dc, tris) = encode_single_forward_draw_vk(
                gpu,
                desc,
                slot,
                cmd,
                pso,
                &mut last_pso,
                mat_buf_id,
                dummy_aux_vk,
                env,
                scene,
                meshes,
                item,
            )?;
            draw_calls += dc;
            triangles += tris;
        }

        // 2. Solid Opaque Fiber Core bucket
        for item in &plan.masked_fiber_draws {
            let pso = pipelines.fiber_pso(FiberVkPsoKey {
                sample_count: active_samples,
                is_fringe: false,
                mirrored_winding: item.mirrored_winding,
            });
            let (dc, tris) = encode_single_forward_draw_vk(
                gpu,
                desc,
                slot,
                cmd,
                pso,
                &mut last_pso,
                bufs.fiber_mats,
                dummy_aux_vk,
                env,
                scene,
                meshes,
                item,
            )?;
            draw_calls += dc;
            triangles += tris;
        }

        // 3. Skybox at Reversed-Z far plane z = 0.0
        if draw_skybox {
            let sky_pso = pipelines.skybox_pso(active_samples);
            if sky_pso != last_pso {
                unsafe {
                    gpu.vk_device()
                        .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, sky_pso);
                }
                last_pso = sky_pso;
            }
            unsafe {
                gpu.vk_device().cmd_draw(cmd, 3, 1, 0, 0);
            }
            draw_calls += 1;
            triangles += 1;
        }

        // 4. In-pass Analytical Subpixel Fiber Fringe + Transparent bucket
        if !plan.split_transparent_pass
            && (!plan.fiber_fringe_draws.is_empty() || !plan.transparent_draws.is_empty())
        {
            for item in &plan.fiber_fringe_draws {
                let pso = pipelines.fiber_pso(FiberVkPsoKey {
                    sample_count: active_samples,
                    is_fringe: true,
                    mirrored_winding: item.mirrored_winding,
                });
                let (dc, tris) = encode_single_forward_draw_vk(
                    gpu,
                    desc,
                    slot,
                    cmd,
                    pso,
                    &mut last_pso,
                    bufs.fiber_mats,
                    dummy_aux_vk,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
            for item in &plan.transparent_draws {
                let pso = pipelines.forward_pso(ForwardVkPsoKey::for_transparent_item(
                    item,
                    active_samples,
                ));
                let mat_buf_id = bufs.buffer_for_class(item.material_class);
                let (dc, tris) = encode_single_forward_draw_vk(
                    gpu,
                    desc,
                    slot,
                    cmd,
                    pso,
                    &mut last_pso,
                    mat_buf_id,
                    dummy_aux_vk,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
        }
        Ok(())
    })();

    unsafe {
        gpu.vk_device().cmd_end_rendering(cmd);
    }
    pass_res?;

    gpu.transition_image(cmd, targets.hdr_color, ro)?;
    if !use_msaa && !plan.split_transparent_pass {
        gpu.transition_image(cmd, targets.main_depth, ro)?;
    }

    if let Some(ts) = ts_rec {
        ts.write_end(cmd, TS_FORWARD_END);
    }

    mark_tx_texture(gpu, targets.hdr_color);
    if !use_msaa {
        mark_tx_texture(gpu, targets.main_depth);
    }
    Ok((draw_calls, triangles))
}

#[allow(clippy::too_many_arguments)]
pub fn encode_transparent_pass(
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
    target_hdr: TextureId,
    ibl_cube_tex: TextureId,
    shadow_map_tex: TextureId,
) -> Result<(u32, u64), GpuError> {
    let Some(ref bufs) = scene.gpu_buffers else {
        return Ok((0, 0));
    };
    if plan.transparent_draws.is_empty() && plan.fiber_fringe_draws.is_empty() {
        return Ok((0, 0));
    }
    let dummy_aux = meshes
        .dummy_aux_buffer()
        .ok_or_else(|| GpuError::Backend("missing dummy aux buffer".into()))?;
    let depth_id = targets
        .aux_gbuf
        .as_ref()
        .map(|g| g.aux_depth)
        .unwrap_or(targets.main_depth);

    let slot = tx.slot();
    let cmd = tx.command_buffer();
    let ext = plan.internal_extent;
    let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

    let screen_ao_id = if plan.has_screen_ao_pass() {
        targets
            .ao
            .as_ref()
            .map(|a| a.ao_contact_full)
            .unwrap_or(env.dummy_screen_ao)
    } else {
        env.dummy_screen_ao
    };

    gpu.transition_image(cmd, ibl_cube_tex, ro)?;
    gpu.transition_image(cmd, shadow_map_tex, ro)?;
    gpu.transition_image(cmd, screen_ao_id, ro)?;
    gpu.transition_image(cmd, target_hdr, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
    gpu.transition_image(
        cmd,
        depth_id,
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    )?;

    let set0 = allocate_scene_set0(
        gpu,
        desc,
        slot,
        transient,
        bufs.tissue_mats,
        env,
        ibl_cube_tex,
        shadow_map_tex,
        screen_ao_id,
    )?;

    let color_view = gpu.vk_image_info(target_hdr)?.default_view;
    let depth_view = gpu.vk_image_info(depth_id)?.default_view;
    let color_att = [vk::RenderingAttachmentInfo::default()
        .image_view(color_view)
        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .load_op(vk::AttachmentLoadOp::LOAD)
        .store_op(vk::AttachmentStoreOp::STORE)];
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

    let dummy_aux_vk = gpu.vk_buffer(dummy_aux)?;
    let mut draw_calls = 0u32;
    let mut triangles = 0u64;

    let pass_res: Result<(), GpuError> = (|| {
        let mut last_pso = vk::Pipeline::null();
        for item in &plan.fiber_fringe_draws {
            let pso = pipelines.fiber_pso(FiberVkPsoKey {
                sample_count: 1,
                is_fringe: true,
                mirrored_winding: item.mirrored_winding,
            });
            let (dc, tris) = encode_single_forward_draw_vk(
                gpu,
                desc,
                slot,
                cmd,
                pso,
                &mut last_pso,
                bufs.fiber_mats,
                dummy_aux_vk,
                env,
                scene,
                meshes,
                item,
            )?;
            draw_calls += dc;
            triangles += tris;
        }
        for item in &plan.transparent_draws {
            let pso = pipelines.forward_pso(ForwardVkPsoKey::for_transparent_item(item, 1));
            let mat_buf_id = bufs.buffer_for_class(item.material_class);
            let (dc, tris) = encode_single_forward_draw_vk(
                gpu,
                desc,
                slot,
                cmd,
                pso,
                &mut last_pso,
                mat_buf_id,
                dummy_aux_vk,
                env,
                scene,
                meshes,
                item,
            )?;
            draw_calls += dc;
            triangles += tris;
        }
        Ok(())
    })();

    unsafe {
        gpu.vk_device().cmd_end_rendering(cmd);
    }
    pass_res?;

    gpu.transition_image(cmd, target_hdr, ro)?;
    gpu.transition_image(cmd, depth_id, ro)?;
    mark_tx_texture(gpu, target_hdr);
    Ok((draw_calls, triangles))
}

#[allow(clippy::too_many_arguments)]
fn encode_single_forward_draw_vk(
    gpu: &mut VulkanGpu,
    desc: &mut VulkanDescriptors,
    slot: usize,
    cmd: vk::CommandBuffer,
    pso: vk::Pipeline,
    last_pso: &mut vk::Pipeline,
    mat_buf_id: BufferId,
    dummy_aux_vk: vk::Buffer,
    env: &EnvironmentAssets,
    scene: &SceneState,
    meshes: &MeshCache,
    item: &PlannedDrawItem,
) -> Result<(u32, u64), GpuError> {
    let Some(mesh) = meshes.get(item.mesh_id) else {
        return Ok((0, 0));
    };
    if pso != *last_pso {
        unsafe {
            gpu.vk_device()
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pso);
        }
        *last_pso = pso;
    }

    let base_vk = gpu.vk_buffer(mesh.base_vb)?;
    let aux_vk = match mesh.aux_vb {
        Some(id) => gpu.vk_buffer(id)?,
        None => dummy_aux_vk,
    };
    let ib_vk = gpu.vk_buffer(mesh.ib)?;
    let mat_vk = gpu.vk_buffer(mat_buf_id)?;

    let white_view = gpu.vk_image_info(env.dummy_white_rgba8)?.default_view;
    let flat_n_view = gpu.vk_image_info(env.dummy_flat_normal_rgba8)?.default_view;

    let (albedo_view, normal_view, orm_view, emissive_view) =
        if item.material_class == MAT_CLASS_STANDARD {
            let tset = scene.materials.standard_texture_set(item.material_slot_index);
            let a = match tset.albedo {
                Some(v) => gpu.vk_view_info(v, TextureUsage::SAMPLED)?.view,
                None => white_view,
            };
            let n = match tset.normal {
                Some(v) => gpu.vk_view_info(v, TextureUsage::SAMPLED)?.view,
                None => flat_n_view,
            };
            let o = match tset.orm {
                Some(v) => gpu.vk_view_info(v, TextureUsage::SAMPLED)?.view,
                None => white_view,
            };
            let e = match tset.emissive {
                Some(v) => gpu.vk_view_info(v, TextureUsage::SAMPLED)?.view,
                None => white_view,
            };
            (a, n, o, e)
        } else if item.material_class == MAT_CLASS_UNLIT {
            let uset = scene.materials.unlit_texture_set(item.material_slot_index);
            let c = match uset.color {
                Some(v) => gpu.vk_view_info(v, TextureUsage::SAMPLED)?.view,
                None => white_view,
            };
            (c, flat_n_view, white_view, white_view)
        } else {
            (white_view, flat_n_view, white_view, white_view)
        };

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
        orm_view,
        emissive_view,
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

    Ok((1, mesh.triangle_count()))
}
