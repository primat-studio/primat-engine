//! Metal 3.1 Forward PBR + 9-Class Compositional Material & Standalone Transparent pass encoders.

use primat_gpu::metal_sys::objc2::runtime::ProtocolObject;
use primat_gpu::metal_sys::objc2_metal::{
    MTLBuffer, MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLCounterSampleBuffer,
    MTLCullMode, MTLLoadAction, MTLPrimitiveType, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLRenderPipelineState, MTLStoreAction,
};
use primat_gpu::{BufferId, FrameTransaction, GpuError, MetalGpu, TextureId, TextureUsage};

use crate::abi::{
    FC_HAS_VERTEX_DISPLACEMENT, FrameUniforms, MAT_CLASS_FIBER, MAT_CLASS_STANDARD,
    MAT_CLASS_UNLIT, PartUniforms, R3D_FB_FRAME, R3D_FB_LIGHT_INDICES, R3D_FB_LIGHTS,
    R3D_FB_MATERIALS, R3D_FB_PART, R3D_FB_SHADOWS, R3D_FS_LINEAR_CLAMP, R3D_FS_LINEAR_REPEAT,
    R3D_FS_SHADOW_CMP, R3D_FT_ALBEDO_TEX, R3D_FT_DFG_LUT, R3D_FT_EMISSIVE_TEX, R3D_FT_IBL_CUBE,
    R3D_FT_NORMAL_TEX, R3D_FT_ORM_TEX, R3D_FT_SCREEN_AO, R3D_FT_SHADOW_MAPS, R3D_FT_SSS_LUT,
    R3D_VB_AUX, R3D_VB_BASE, R3D_VB_FRAME, R3D_VB_PART, R3D_VB_PREV_BASE,
    R3D_VB_TISSUE_MATERIALS,
};
use crate::environment::EnvironmentAssets;
use crate::mesh_cache::MeshCache;
use crate::metal::passes::{
    ViewTransientBuffers, bytes_ptr, draw_indexed_mesh, mark_tx_texture, set_cull_and_winding,
    set_viewport_extent,
};
use crate::metal::pipeline::{ForwardPsoKey, MetalPipelines};
use crate::metal::sampling::MetalSamplers;
use crate::metal::timing::{TS_FORWARD_END, TS_FORWARD_START, attach_render_pass_timestamps};
use crate::plan::{FramePlan3d, PlannedDrawItem};
use crate::scene_cache::SceneState;
use crate::targets::ViewGpuTargets;

#[allow(clippy::too_many_arguments)]
pub fn encode_forward_pass(
    gpu: &mut MetalGpu,
    tx: &FrameTransaction,
    pipelines: &MetalPipelines,
    samplers: &MetalSamplers,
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
    sample_buf: Option<&ProtocolObject<dyn MTLCounterSampleBuffer>>,
) -> Result<(u32, u64), GpuError> {
    let Some(ref bufs) = scene.gpu_buffers else {
        return Ok((0, 0));
    };
    let dummy_aux = meshes
        .dummy_aux_buffer()
        .ok_or_else(|| GpuError::Backend("missing dummy aux buffer".into()))?;

    let use_msaa =
        plan.msaa_samples > 1 && targets.msaa_color.is_some() && targets.msaa_depth.is_some();
    let hdr_mtl = gpu.mtl_texture(targets.hdr_color)?;
    let main_depth_mtl = gpu.mtl_texture(targets.main_depth)?;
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

    let rpd = MTLRenderPassDescriptor::new();
    unsafe {
        let c0 = rpd.colorAttachments().objectAtIndexedSubscript(0);
        c0.setLoadAction(MTLLoadAction::Clear);
        c0.setClearColor(MTLClearColor {
            red: eff_clear[0] as f64,
            green: eff_clear[1] as f64,
            blue: eff_clear[2] as f64,
            alpha: eff_clear[3] as f64,
        });
        if use_msaa {
            let msaa_c = gpu.mtl_texture(targets.msaa_color.unwrap())?;
            c0.setTexture(Some(msaa_c));
            c0.setResolveTexture(Some(hdr_mtl));
            c0.setStoreAction(MTLStoreAction::MultisampleResolve);
        } else {
            c0.setTexture(Some(hdr_mtl));
            c0.setStoreAction(MTLStoreAction::Store);
        }
    }
    let d_att = rpd.depthAttachment();
    d_att.setLoadAction(MTLLoadAction::Clear);
    d_att.setClearDepth(0.0);
    if use_msaa {
        let msaa_d = gpu.mtl_texture(targets.msaa_depth.unwrap())?;
        d_att.setTexture(Some(msaa_d));
        d_att.setStoreAction(MTLStoreAction::DontCare);
    } else {
        d_att.setTexture(Some(main_depth_mtl));
        d_att.setStoreAction(MTLStoreAction::Store);
    }

    attach_render_pass_timestamps(
        &rpd,
        sample_buf,
        Some(TS_FORWARD_START),
        Some(TS_FORWARD_END),
        false,
    );

    let enc = tx
        .command_buffer()
        .renderCommandEncoderWithDescriptor(&rpd)
        .ok_or_else(|| GpuError::Backend("failed creating forward render encoder".into()))?;

    let active_samples = if use_msaa { plan.msaa_samples } else { 1 };
    let mut draw_calls = 0u32;
    let mut triangles = 0u64;

    let pass_res: Result<(), GpuError> = (|| {
        set_viewport_extent(&enc, plan.internal_extent);

        let screen_ao_id = if plan.has_screen_ao_pass() {
            targets
                .ao
                .as_ref()
                .map(|a| a.ao_contact_full)
                .unwrap_or(env.dummy_screen_ao)
        } else {
            env.dummy_screen_ao
        };

        bind_forward_shared_resources(
            gpu,
            &enc,
            samplers,
            env,
            scene,
            transient,
            plan,
            ibl_cube_tex,
            shadow_map_tex,
            screen_ao_id,
        )?;

        let fixed_set = pipelines.fixed_forward_set(active_samples);
        let dummy_aux_mtl = gpu.mtl_buffer(dummy_aux)?;

        if plan.run_overdraw {
            enc.setDepthStencilState(Some(&pipelines.depth_disabled));
            for item in plan.opaque_draws.iter().chain(plan.transparent_draws.iter()) {
                let pso = pipelines.overdraw_main_pso(item.spec_bits);
                let (dc, tris) = encode_single_forward_draw(
                    gpu,
                    &enc,
                    pso,
                    bufs.standard_mats,
                    dummy_aux_mtl,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
            for item in &plan.masked_fiber_draws {
                let (dc, tris) = encode_single_forward_draw(
                    gpu,
                    &enc,
                    &pipelines.overdraw_fiber,
                    bufs.fiber_mats,
                    dummy_aux_mtl,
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
            enc.setDepthStencilState(Some(&pipelines.depth_disabled));
            for item in plan.opaque_draws.iter().chain(plan.transparent_draws.iter()) {
                let pso = pipelines.xray_main_pso(item.spec_bits);
                let (dc, tris) = encode_single_forward_draw(
                    gpu,
                    &enc,
                    pso,
                    bufs.standard_mats,
                    dummy_aux_mtl,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
            for item in &plan.masked_fiber_draws {
                let (dc, tris) = encode_single_forward_draw(
                    gpu,
                    &enc,
                    &pipelines.xray_fiber,
                    bufs.fiber_mats,
                    dummy_aux_mtl,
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
            enc.setDepthStencilState(Some(&pipelines.depth_write_ge));
            for item in plan.opaque_draws.iter().chain(plan.masked_fiber_draws.iter()) {
                let Some(mesh) = meshes.get(item.mesh_id) else {
                    continue;
                };
                if mesh.index_count == 0 {
                    continue;
                }
                let base_mtl = gpu.mtl_buffer(mesh.base_vb)?;
                let aux_mtl = match mesh.aux_vb {
                    Some(id) => gpu.mtl_buffer(id)?,
                    None => dummy_aux_mtl,
                };
                let ib_mtl = gpu.mtl_buffer(mesh.ib)?;
                let pso = pipelines.wireframe_main_pso(item.spec_bits);
                enc.setRenderPipelineState(pso);
                set_cull_and_winding(&enc, item.double_sided, item.mirrored_winding);
                unsafe {
                    enc.setVertexBuffer_offset_atIndex(Some(base_mtl), 0, R3D_VB_BASE);
                    enc.setVertexBuffer_offset_atIndex(Some(aux_mtl), 0, R3D_VB_AUX);
                    enc.setVertexBuffer_offset_atIndex(Some(ib_mtl), 0, R3D_VB_PREV_BASE);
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
                    enc.drawPrimitives_vertexStart_vertexCount(
                        MTLPrimitiveType::Triangle,
                        0,
                        mesh.index_count as usize,
                    );
                }
                draw_calls += 1;
                triangles += mesh.triangle_count();
            }
            return Ok(());
        }

        if plan.run_point_cloud {
            enc.setDepthStencilState(Some(&pipelines.depth_write_ge));
            for item in &plan.opaque_draws {
                let pso = pipelines.pointcloud_depth_pso(item.spec_bits);
                let (dc, tris) = encode_single_forward_draw(
                    gpu,
                    &enc,
                    pso,
                    bufs.standard_mats,
                    dummy_aux_mtl,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
            enc.setDepthStencilState(Some(&pipelines.depth_read_ge));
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
                let base_mtl = gpu.mtl_buffer(mesh.base_vb)?;
                let aux_mtl = match mesh.aux_vb {
                    Some(id) => gpu.mtl_buffer(id)?,
                    None => dummy_aux_mtl,
                };
                let pso = pipelines.points_main_pso(item.spec_bits);
                enc.setRenderPipelineState(pso);
                enc.setCullMode(MTLCullMode::None);
                unsafe {
                    enc.setVertexBuffer_offset_atIndex(Some(base_mtl), 0, R3D_VB_BASE);
                    enc.setVertexBuffer_offset_atIndex(Some(aux_mtl), 0, R3D_VB_AUX);
                    enc.setVertexBytes_length_atIndex(
                        bytes_ptr(&item.uniforms),
                        std::mem::size_of::<PartUniforms>(),
                        R3D_VB_PART,
                    );
                    enc.drawPrimitives_vertexStart_vertexCount(
                        MTLPrimitiveType::Triangle,
                        0,
                        (pt_count as usize) * 6,
                    );
                }
                draw_calls += 1;
                triangles += (pt_count as u64) * 2;
            }
            return Ok(());
        }

        if plan.run_clay {
            enc.setDepthStencilState(Some(&pipelines.depth_write_ge));
            for item in &plan.opaque_draws {
                let disp_idx =
                    usize::from((item.spec_bits & (1u32 << FC_HAS_VERTEX_DISPLACEMENT)) != 0);
                let pso = &fixed_set.clay_main[disp_idx];
                let (dc, tris) = encode_single_forward_draw(
                    gpu,
                    &enc,
                    pso,
                    bufs.standard_mats,
                    dummy_aux_mtl,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
            for item in &plan.masked_fiber_draws {
                let (dc, tris) = encode_single_forward_draw(
                    gpu,
                    &enc,
                    &fixed_set.clay_fiber,
                    bufs.fiber_mats,
                    dummy_aux_mtl,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
            if draw_skybox {
                enc.setRenderPipelineState(&fixed_set.skybox);
                enc.setDepthStencilState(Some(&pipelines.depth_read_ge));
                enc.setCullMode(MTLCullMode::None);
                unsafe {
                    enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
                }
                draw_calls += 1;
                triangles += 1;
            }
            return Ok(());
        }

        // 1. Opaque bucket across all non-fiber material classes
        enc.setDepthStencilState(Some(&pipelines.depth_write_ge));
        for item in &plan.opaque_draws {
            let key = ForwardPsoKey::for_opaque_item(item, active_samples);
            let pso = pipelines.forward_pso(key);
            let mat_buf_id = bufs.buffer_for_class(item.material_class);
            let (dc, tris) = encode_single_forward_draw(
                gpu,
                &enc,
                pso,
                mat_buf_id,
                dummy_aux_mtl,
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
            let (dc, tris) = encode_single_forward_draw(
                gpu,
                &enc,
                &fixed_set.fiber_core,
                bufs.fiber_mats,
                dummy_aux_mtl,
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
            enc.setRenderPipelineState(&fixed_set.skybox);
            enc.setDepthStencilState(Some(&pipelines.depth_read_ge));
            enc.setCullMode(MTLCullMode::None);
            unsafe {
                enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
            draw_calls += 1;
            triangles += 1;
        }

        // 4. In-pass Analytical Subpixel Fiber Fringe + Transparent bucket
        if !plan.split_transparent_pass
            && (!plan.fiber_fringe_draws.is_empty() || !plan.transparent_draws.is_empty())
        {
            enc.setDepthStencilState(Some(&pipelines.depth_read_ge));
            for item in &plan.fiber_fringe_draws {
                let (dc, tris) = encode_single_forward_draw(
                    gpu,
                    &enc,
                    &fixed_set.fiber_fringe,
                    bufs.fiber_mats,
                    dummy_aux_mtl,
                    env,
                    scene,
                    meshes,
                    item,
                )?;
                draw_calls += dc;
                triangles += tris;
            }
            for item in &plan.transparent_draws {
                let key = ForwardPsoKey::for_transparent_item(item, active_samples);
                let pso = pipelines.forward_pso(key);
                let mat_buf_id = bufs.buffer_for_class(item.material_class);
                let (dc, tris) = encode_single_forward_draw(
                    gpu,
                    &enc,
                    pso,
                    mat_buf_id,
                    dummy_aux_mtl,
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

    enc.endEncoding();
    pass_res?;
    mark_tx_texture(gpu, targets.hdr_color);
    if !use_msaa {
        mark_tx_texture(gpu, targets.main_depth);
    }
    Ok((draw_calls, triangles))
}

#[allow(clippy::too_many_arguments)]
pub fn encode_transparent_pass(
    gpu: &mut MetalGpu,
    tx: &FrameTransaction,
    pipelines: &MetalPipelines,
    samplers: &MetalSamplers,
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

    let color_mtl = gpu.mtl_texture(target_hdr)?;
    let depth_mtl = gpu.mtl_texture(depth_id)?;
    let rpd = MTLRenderPassDescriptor::new();
    unsafe {
        let c0 = rpd.colorAttachments().objectAtIndexedSubscript(0);
        c0.setTexture(Some(color_mtl));
        c0.setLoadAction(MTLLoadAction::Load);
        c0.setStoreAction(MTLStoreAction::Store);
    }
    let d_att = rpd.depthAttachment();
    d_att.setTexture(Some(depth_mtl));
    d_att.setLoadAction(MTLLoadAction::Load);
    d_att.setStoreAction(MTLStoreAction::Store);

    let enc = tx
        .command_buffer()
        .renderCommandEncoderWithDescriptor(&rpd)
        .ok_or_else(|| GpuError::Backend("failed creating transparent render encoder".into()))?;

    let mut draw_calls = 0u32;
    let mut triangles = 0u64;

    let pass_res: Result<(), GpuError> = (|| {
        set_viewport_extent(&enc, plan.internal_extent);
        enc.setDepthStencilState(Some(&pipelines.depth_read_ge));

        let screen_ao_id = if plan.has_screen_ao_pass() {
            targets
                .ao
                .as_ref()
                .map(|a| a.ao_contact_full)
                .unwrap_or(env.dummy_screen_ao)
        } else {
            env.dummy_screen_ao
        };

        bind_forward_shared_resources(
            gpu,
            &enc,
            samplers,
            env,
            scene,
            transient,
            plan,
            ibl_cube_tex,
            shadow_map_tex,
            screen_ao_id,
        )?;

        let fixed_set = pipelines.fixed_forward_set(1);
        let dummy_aux_mtl = gpu.mtl_buffer(dummy_aux)?;

        for item in &plan.fiber_fringe_draws {
            let (dc, tris) = encode_single_forward_draw(
                gpu,
                &enc,
                &fixed_set.fiber_fringe,
                bufs.fiber_mats,
                dummy_aux_mtl,
                env,
                scene,
                meshes,
                item,
            )?;
            draw_calls += dc;
            triangles += tris;
        }

        for item in &plan.transparent_draws {
            let key = ForwardPsoKey::for_transparent_item(item, 1);
            let pso = pipelines.forward_pso(key);
            let mat_buf_id = bufs.buffer_for_class(item.material_class);
            let (dc, tris) = encode_single_forward_draw(
                gpu,
                &enc,
                pso,
                mat_buf_id,
                dummy_aux_mtl,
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

    enc.endEncoding();
    pass_res?;
    mark_tx_texture(gpu, target_hdr);
    Ok((draw_calls, triangles))
}

#[allow(clippy::too_many_arguments)]
fn bind_forward_shared_resources(
    gpu: &MetalGpu,
    enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    samplers: &MetalSamplers,
    env: &EnvironmentAssets,
    scene: &SceneState,
    transient: &ViewTransientBuffers,
    plan: &FramePlan3d,
    ibl_cube_tex: TextureId,
    shadow_map_tex: TextureId,
    screen_ao_tex: TextureId,
) -> Result<(), GpuError> {
    let bufs = scene
        .gpu_buffers
        .as_ref()
        .ok_or_else(|| GpuError::Backend("missing scene GPU buffers".into()))?;

    let tissue_mats_mtl = gpu.mtl_buffer(bufs.tissue_mats)?;

    let ibl_mtl = gpu.mtl_texture(ibl_cube_tex)?;
    let dfg_mtl = gpu.mtl_texture(env.dfg_lut)?;
    let sss_lut_mtl = gpu.mtl_texture(env.skin_sss_lut)?;
    let shadow_mtl = gpu.mtl_texture(shadow_map_tex)?;
    let screen_ao_mtl = gpu.mtl_texture(screen_ao_tex)?;
    let white_mtl = gpu.mtl_texture(env.dummy_white_rgba8)?;
    let normal_mtl = gpu.mtl_texture(env.dummy_flat_normal_rgba8)?;

    unsafe {
        enc.setVertexBytes_length_atIndex(
            bytes_ptr(&plan.frame_uniforms),
            std::mem::size_of::<FrameUniforms>(),
            R3D_VB_FRAME,
        );
        enc.setVertexBuffer_offset_atIndex(Some(tissue_mats_mtl), 0, R3D_VB_TISSUE_MATERIALS);

        enc.setFragmentBytes_length_atIndex(
            bytes_ptr(&plan.frame_uniforms),
            std::mem::size_of::<FrameUniforms>(),
            R3D_FB_FRAME,
        );
        enc.setFragmentBuffer_offset_atIndex(
            Some(&transient.lights_buf),
            transient.lights_offset,
            R3D_FB_LIGHTS,
        );
        enc.setFragmentBuffer_offset_atIndex(
            Some(&transient.shadows_buf),
            transient.shadows_offset,
            R3D_FB_SHADOWS,
        );
        enc.setFragmentBuffer_offset_atIndex(
            Some(&transient.light_indices_buf),
            transient.light_indices_offset,
            R3D_FB_LIGHT_INDICES,
        );

        enc.setFragmentTexture_atIndex(Some(ibl_mtl), R3D_FT_IBL_CUBE);
        enc.setFragmentTexture_atIndex(Some(dfg_mtl), R3D_FT_DFG_LUT);
        enc.setFragmentTexture_atIndex(Some(sss_lut_mtl), R3D_FT_SSS_LUT);
        enc.setFragmentTexture_atIndex(Some(shadow_mtl), R3D_FT_SHADOW_MAPS);
        enc.setFragmentTexture_atIndex(Some(screen_ao_mtl), R3D_FT_SCREEN_AO);
        enc.setFragmentTexture_atIndex(Some(white_mtl), R3D_FT_ALBEDO_TEX);
        enc.setFragmentTexture_atIndex(Some(normal_mtl), R3D_FT_NORMAL_TEX);
        enc.setFragmentTexture_atIndex(Some(white_mtl), R3D_FT_ORM_TEX);
        enc.setFragmentTexture_atIndex(Some(white_mtl), R3D_FT_EMISSIVE_TEX);

        enc.setFragmentSamplerState_atIndex(Some(&samplers.linear_clamp), R3D_FS_LINEAR_CLAMP);
        enc.setFragmentSamplerState_atIndex(Some(&samplers.linear_repeat), R3D_FS_LINEAR_REPEAT);
        enc.setFragmentSamplerState_atIndex(Some(&samplers.shadow_cmp), R3D_FS_SHADOW_CMP);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_single_forward_draw(
    gpu: &MetalGpu,
    enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    pipe: &ProtocolObject<dyn MTLRenderPipelineState>,
    mat_buf_id: BufferId,
    dummy_aux_mtl: &ProtocolObject<dyn MTLBuffer>,
    env: &EnvironmentAssets,
    scene: &SceneState,
    meshes: &MeshCache,
    item: &PlannedDrawItem,
) -> Result<(u32, u64), GpuError> {
    let Some(mesh) = meshes.get(item.mesh_id) else {
        return Ok((0, 0));
    };
    let base_mtl = gpu.mtl_buffer(mesh.base_vb)?;
    let aux_mtl = match mesh.aux_vb {
        Some(id) => gpu.mtl_buffer(id)?,
        None => dummy_aux_mtl,
    };
    let ib_mtl = gpu.mtl_buffer(mesh.ib)?;
    let mat_mtl = gpu.mtl_buffer(mat_buf_id)?;

    enc.setRenderPipelineState(pipe);
    set_cull_and_winding(enc, item.double_sided, item.mirrored_winding);

    if item.material_class == MAT_CLASS_STANDARD {
        let tset = scene.materials.standard_texture_set(item.material_slot_index);
        let white_mtl = gpu.mtl_texture(env.dummy_white_rgba8)?;
        let flat_n_mtl = gpu.mtl_texture(env.dummy_flat_normal_rgba8)?;
        let albedo_mtl = match tset.albedo {
            Some(v) => gpu.mtl_texture_for_view(v, TextureUsage::SAMPLED)?,
            None => white_mtl,
        };
        let normal_mtl = match tset.normal {
            Some(v) => gpu.mtl_texture_for_view(v, TextureUsage::SAMPLED)?,
            None => flat_n_mtl,
        };
        let orm_mtl = match tset.orm {
            Some(v) => gpu.mtl_texture_for_view(v, TextureUsage::SAMPLED)?,
            None => white_mtl,
        };
        let emissive_mtl = match tset.emissive {
            Some(v) => gpu.mtl_texture_for_view(v, TextureUsage::SAMPLED)?,
            None => white_mtl,
        };
        unsafe {
            enc.setFragmentTexture_atIndex(Some(albedo_mtl), R3D_FT_ALBEDO_TEX);
            enc.setFragmentTexture_atIndex(Some(normal_mtl), R3D_FT_NORMAL_TEX);
            enc.setFragmentTexture_atIndex(Some(orm_mtl), R3D_FT_ORM_TEX);
            enc.setFragmentTexture_atIndex(Some(emissive_mtl), R3D_FT_EMISSIVE_TEX);
        }
    } else if item.material_class == MAT_CLASS_UNLIT {
        let uset = scene.materials.unlit_texture_set(item.material_slot_index);
        let white_mtl = gpu.mtl_texture(env.dummy_white_rgba8)?;
        let color_mtl = match uset.color {
            Some(v) => gpu.mtl_texture_for_view(v, TextureUsage::SAMPLED)?,
            None => white_mtl,
        };
        unsafe {
            enc.setFragmentTexture_atIndex(Some(color_mtl), R3D_FT_ALBEDO_TEX);
        }
    }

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
        enc.setFragmentBuffer_offset_atIndex(Some(mat_mtl), 0, R3D_FB_MATERIALS);
        draw_indexed_mesh(enc, mesh.index_count, mesh.index_type, ib_mtl);
    }

    Ok((1, mesh.triangle_count()))
}
