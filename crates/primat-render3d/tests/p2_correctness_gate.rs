//! Phase 2 GPU Correctness & Transactional Frame Lifecycle Regression Gate (`CRIT-02`, `CRIT-03`,
//! `HIGH-03`, `HIGH-04`, `MED-01`, `MED-02`, `MED-06`).

use std::f32::consts::{PI, TAU};

use glam::{Mat4, Vec3};
use primat_gpu::{
    Extent2D, GpuDependency, GpuError, NativeGpu, SampleLeaseId, TextureDesc, TextureFormat,
    TextureId, TextureUsage,
};
use primat_render3d::Renderer3d;
use primat_view3d::{
    AaMode, Aabb3, CameraDesc, IndexData, LightDesc3D, LightId, MaterialDesc, MaterialId,
    MeshCreate, MeshId, MeshUpdate, PartDesc, PartId, RequestViewResult, SceneDelta3D, SceneId,
    ShadowQualityMode, StandardMaterialDesc, VertexStreams, ViewId, ViewQuality, ViewRequest3D,
};

#[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
struct FullscreenBlitHelper {
    pso: primat_gpu::metal_sys::objc2::rc::Retained<
        primat_gpu::metal_sys::objc2::runtime::ProtocolObject<
            dyn primat_gpu::metal_sys::objc2_metal::MTLRenderPipelineState,
        >,
    >,
}

#[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
struct FullscreenBlitHelper;

#[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
fn build_fullscreen_blit_pso(gpu: &NativeGpu) -> FullscreenBlitHelper {
    use primat_gpu::metal_sys::objc2_foundation::NSString;
    use primat_gpu::metal_sys::objc2_metal::{
        MTLDevice, MTLLibrary, MTLPixelFormat, MTLRenderPipelineDescriptor,
    };
    const BLIT_MSL: &str = r#"
        #include <metal_stdlib>
        using namespace metal;
        struct Out {
            float4 pos [[position]];
            float2 uv;
        };
        vertex Out vs_q(uint vid [[vertex_id]]) {
            const float2 p[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
            const float2 u[3] = { float2(0.0, 1.0), float2(2.0, 1.0), float2(0.0, -1.0) };
            Out o;
            o.pos = float4(p[vid], 0.0, 1.0);
            o.uv = u[vid];
            return o;
        }
        fragment float4 fs_q(Out in [[stage_in]], texture2d<float> tex [[texture(0)]], sampler s [[sampler(0)]]) {
            return tex.sample(s, in.uv);
        }
    "#;
    let lib = gpu.compile_msl_source(BLIT_MSL).unwrap();
    let vs = lib.newFunctionWithName(&NSString::from_str("vs_q")).unwrap();
    let fs = lib.newFunctionWithName(&NSString::from_str("fs_q")).unwrap();
    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(&vs));
    desc.setFragmentFunction(Some(&fs));
    let att = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
    att.setPixelFormat(MTLPixelFormat::BGRA8Unorm_sRGB);
    let pso = gpu
        .mtl_device()
        .newRenderPipelineStateWithDescriptor_error(&desc)
        .unwrap();
    FullscreenBlitHelper { pso }
}

#[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
fn build_fullscreen_blit_pso(_gpu: &NativeGpu) -> FullscreenBlitHelper {
    FullscreenBlitHelper
}

#[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
fn encode_viewport_sample_pass(
    gpu: &mut NativeGpu,
    tx: &primat_gpu::FrameTransaction,
    helper: &FullscreenBlitHelper,
    vp: primat_gpu::ViewportSource,
    dst_tex: TextureId,
) {
    use primat_gpu::metal_sys::objc2::Message;
    use primat_gpu::metal_sys::objc2_metal::{
        MTLCommandBuffer, MTLCommandEncoder, MTLPrimitiveType, MTLRenderCommandEncoder,
    };
    use primat_gpu::{LinearClearColor, make_clear_render_pass};

    gpu.validate_viewports(&[vp], tx.serial())
        .expect("ViewportSource must validate for consumer transaction");
    let src_mtl = gpu
        .mtl_texture_for_view(vp.output, TextureUsage::SAMPLED)
        .unwrap()
        .retain();
    let dst_mtl = gpu.mtl_texture(dst_tex).unwrap().retain();
    let rpd = make_clear_render_pass(&dst_mtl, LinearClearColor::DARK_DEFAULT);
    let enc = tx
        .command_buffer()
        .renderCommandEncoderWithDescriptor(&rpd)
        .unwrap();
    enc.setRenderPipelineState(&helper.pso);
    unsafe {
        enc.setFragmentTexture_atIndex(Some(&src_mtl), 0);
        enc.setFragmentSamplerState_atIndex(Some(gpu.linear_sampler()), 0);
        enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    }
    enc.endEncoding();
}

#[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
fn encode_viewport_sample_pass(
    gpu: &mut NativeGpu,
    tx: &primat_gpu::FrameTransaction,
    _helper: &FullscreenBlitHelper,
    vp: primat_gpu::ViewportSource,
    dst_tex: TextureId,
) {
    use primat_gpu::vulkan_sys::vk;

    gpu.validate_viewports(&[vp], tx.serial())
        .expect("ViewportSource must validate for consumer transaction");
    let src_vinfo = gpu.vk_view_info(vp.output, TextureUsage::SAMPLED).unwrap();
    let dst_info = gpu.vk_image_info(dst_tex).unwrap();
    let cmd = tx.command_buffer();
    gpu.transition_image(cmd, src_vinfo.texture_id, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .unwrap();
    gpu.transition_image(cmd, dst_tex, vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .unwrap();
    let region = [vk::ImageCopy2::default()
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
        .extent(vk::Extent3D {
            width: dst_info.extent_px.width,
            height: dst_info.extent_px.height,
            depth: 1,
        })];
    let copy_info = vk::CopyImageInfo2::default()
        .src_image(src_vinfo.image)
        .src_image_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .dst_image(dst_info.image)
        .dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .regions(&region);
    unsafe {
        gpu.vk_device().cmd_copy_image2(cmd, &copy_info);
    }
    gpu.transition_image(
        cmd,
        src_vinfo.texture_id,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )
    .unwrap();
    gpu.transition_image(cmd, dst_tex, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .unwrap();
}

fn make_sphere(mesh_id: MeshId, radius: f32, segs_u: u32, segs_v: u32) -> MeshCreate {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut tangents = Vec::new();
    let mut uv0 = Vec::new();
    let mut indices = Vec::new();

    for iv in 0..=segs_v {
        let v = iv as f32 / segs_v as f32;
        let phi = v * PI;
        let sp = phi.sin();
        let cp = phi.cos();
        for iu in 0..=segs_u {
            let u = iu as f32 / segs_u as f32;
            let theta = u * TAU;
            let st = theta.sin();
            let ct = theta.cos();
            let n = Vec3::new(sp * ct, cp, sp * st).normalize();
            let t = Vec3::new(-st, 0.0, ct).normalize_or(Vec3::X);
            positions.push((n * radius).to_array());
            normals.push(n.to_array());
            tangents.push([t.x, t.y, t.z, 1.0]);
            uv0.push([u, v]);
        }
    }

    let stride = segs_u + 1;
    for iv in 0..segs_v {
        for iu in 0..segs_u {
            let a = iv * stride + iu;
            let b = a + 1;
            let c = (iv + 1) * stride + iu;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }

    let streams = VertexStreams {
        positions,
        normals,
        tangents,
        uv0,
        ..Default::default()
    };
    let bounds = streams.compute_bounds();
    MeshCreate {
        mesh_id,
        topology_revision: 1,
        vertex_revision: 1,
        streams,
        indices: IndexData::U32(indices),
        bounds,
    }
}

fn make_floor(mesh_id: MeshId, half_w: f32, half_d: f32) -> MeshCreate {
    let streams = VertexStreams {
        positions: vec![
            [-half_w, 0.0, half_d],
            [half_w, 0.0, half_d],
            [half_w, 0.0, -half_d],
            [-half_w, 0.0, -half_d],
        ],
        normals: vec![[0.0, 1.0, 0.0]; 4],
        tangents: vec![[1.0, 0.0, 0.0, 1.0]; 4],
        uv0: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        ..Default::default()
    };
    let bounds = streams.compute_bounds();
    MeshCreate {
        mesh_id,
        topology_revision: 1,
        vertex_revision: 1,
        streams,
        indices: IndexData::U16(vec![0, 1, 2, 0, 2, 3]),
        bounds,
    }
}

fn sample_pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn mean_luma_region(rgba: &[u8], width: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> f64 {
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = sample_pixel(rgba, width, x, y);
            sum += 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
            cnt += 1;
        }
    }
    sum / cnt.max(1) as f64
}

/// Regression Test 1: Cancel a frame after encoding mesh vertex, index, and material uploads
/// (and after an incremental `MeshUpdate` AND after an early `CacheHit` on a second view).
/// Verify the next successful frame contains the expected geometry.
#[test]
fn p2_01_cancel_after_mesh_vertex_and_index_uploads_preserves_geometry() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r3d = Renderer3d::new(&mut gpu).unwrap();
    let mut r3d_ref = Renderer3d::new(&mut gpu).unwrap();

    let sphere = make_sphere(MeshId(1), 0.55, 24, 16);
    let orig_positions = sphere.streams.positions.clone();

    let mut delta = SceneDelta3D::new(SceneId::PRIMARY, 1);
    delta.create_meshes.push(sphere);
    delta.upsert_materials.push((
        MaterialId(1),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [0.92, 0.22, 0.18, 1.0],
            roughness: 0.65,
            metallic: 0.0,
            ..Default::default()
        }),
    ));
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(1),
        mesh_id: MeshId(1),
        material_id: MaterialId(1),
        ..Default::default()
    });
    delta.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(-0.45, -0.65, -0.60).normalize(),
            color_linear: [1.0, 0.98, 0.95],
            intensity_lux: 6_000.0,
            cast_shadows: true,
            shadow_bias: 0.0005,
            shadow_normal_bias: 0.002,
            shadow_resolution_hint: 1024,
            bulb_radius: 0.03,
        },
    ));

    r3d.apply_scene_delta(&mut gpu, &delta).unwrap();
    r3d_ref.apply_scene_delta(&mut gpu, &delta).unwrap();

    let ext = Extent2D::new(160, 120);
    let mut quality = ViewQuality::balanced_default();
    quality.shadow_map_size = 1024;
    let req = ViewRequest3D {
        view_id: ViewId(0),
        scene_id: SceneId::PRIMARY,
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.0, 0.0, 2.4),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 40.0_f32.to_radians(),
            ortho_half_height: None,
            near: 0.05,
            far: 20.0,
            camera_revision: 1,
        },
        extent_px: ext,
        quality,
        clear_color: [0.002, 0.002, 0.004, 1.0],
        ..Default::default()
    };

    // Encode mesh vertex + index + material uploads & full 3D pass into `tx1`, then CANCEL `tx1`!
    {
        let tx1 = gpu.try_begin_frame().unwrap();
        let res = r3d.encode_view_into_transaction(&mut gpu, &tx1, &req).unwrap();
        assert!(res.is_queued());
        gpu.cancel_frame(tx1);
    }
    assert_eq!(
        r3d.mesh_upload_counts(),
        (0, 0),
        "cancelled transaction must roll back upload counters"
    );

    // Next committed render MUST re-encode both vertex & index uploads and match clean reference!
    let res_ok = r3d.render_view_offscreen(&mut gpu, &req, true).unwrap();
    assert!(res_ok.is_queued());
    assert_eq!(r3d.mesh_upload_counts(), (1, 1));
    r3d_ref.render_view_offscreen(&mut gpu, &req, true).unwrap();

    // Verify early CacheHit on SceneId::PRIMARY does NOT drain a pending mesh upload queued for SceneId(2)!
    let mut d_other = SceneDelta3D::new(SceneId(2), 1);
    d_other.create_meshes.push(make_sphere(MeshId(2), 0.5, 16, 12));
    d_other.upsert_parts.push(PartDesc {
        part_id: PartId(1),
        mesh_id: MeshId(2),
        material_id: MaterialId(1),
        ..Default::default()
    });
    r3d.apply_scene_delta(&mut gpu, &d_other).unwrap();
    // Calling `render_view_offscreen` for unchanged `ViewId(0)` (`SceneId::PRIMARY`) hits `CacheHit` BEFORE touching `MeshCache`!
    assert!(r3d.render_view_offscreen(&mut gpu, &req, true).unwrap().is_unchanged());
    assert_eq!(
        r3d.mesh_upload_counts(),
        (1, 1),
        "early CacheHit must not flush unrelated pending mesh uploads"
    );
    // Rendering `SceneId(2)` now uploads `MeshId(2)` cleanly!
    let mut req_s2 = req.clone();
    req_s2.view_id = ViewId(2);
    req_s2.scene_id = SceneId(2);
    assert!(r3d.render_view_offscreen(&mut gpu, &req_s2, true).unwrap().is_queued());
    assert_eq!(r3d.mesh_upload_counts(), (2, 2));

    let px_got = gpu
        .readback_texture_rgba8_for_test(r3d.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    let px_ref = gpu
        .readback_texture_rgba8_for_test(r3d_ref.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    assert_eq!(px_got, px_ref);
    let center = sample_pixel(&px_got, ext.width, 80, 60);
    assert!(
        center[0] > 140 && center[0] > center[2].saturating_add(60),
        "center sphere pixel must be bright red: {center:?}"
    );

    // Now apply an incremental `MeshUpdate` shifting `MeshId(1)` to the right (`+0.55` X),
    // encode into `tx2` (with TAA `prev_base_vb` ping-pong), CANCEL `tx2`, then render!
    let shifted_pos: Vec<[f32; 3]> = orig_positions
        .iter()
        .map(|&[x, y, z]| [x + 0.55, y, z])
        .collect();
    let mut delta2 = SceneDelta3D::new(SceneId::PRIMARY, 2);
    delta2.update_meshes.push(MeshUpdate {
        mesh_id: MeshId(1),
        topology_revision: 1,
        vertex_revision: 2,
        positions: Some(shifted_pos),
        normals: None,
        tangents: None,
        color0: None,
        uv1: None,
        surface_attrs: None,
        fiber_attrs: None,
        bounds: Aabb3::EMPTY,
    });
    r3d.apply_scene_delta(&mut gpu, &delta2).unwrap();
    r3d_ref.apply_scene_delta(&mut gpu, &delta2).unwrap();

    let mut req2 = req.clone();
    req2.scene_revision = 2;
    {
        let tx2 = gpu.try_begin_frame().unwrap();
        assert!(r3d.encode_view_into_transaction(&mut gpu, &tx2, &req2).unwrap().is_queued());
        gpu.cancel_frame(tx2);
    }
    assert_eq!(r3d.mesh_upload_counts(), (2, 2));

    assert!(r3d.render_view_offscreen(&mut gpu, &req2, true).unwrap().is_queued());
    assert_eq!(
        r3d.mesh_upload_counts(),
        (3, 2),
        "in-place MeshUpdate retry must upload vertices without re-uploading indices"
    );
    r3d_ref.render_view_offscreen(&mut gpu, &req2, true).unwrap();

    let px_got2 = gpu
        .readback_texture_rgba8_for_test(r3d.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    let px_ref2 = gpu
        .readback_texture_rgba8_for_test(r3d_ref.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    assert_eq!(px_got2, px_ref2);

    r3d.shutdown(&mut gpu);
    r3d_ref.shutdown(&mut gpu);
}

/// Regression Test 3: Cancel a frame after rendering a new viewport or updating temporal history
/// (and after simulated GPU submission failure). Verify invalid output is never treated as cached.
#[test]
fn p2_03_cancel_after_new_viewport_or_taa_history_and_failed_submission_recovery() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r3d = Renderer3d::new(&mut gpu).unwrap();

    let mut delta = SceneDelta3D::new(SceneId::PRIMARY, 1);
    delta.create_meshes.push(make_sphere(MeshId(1), 0.55, 24, 16));
    delta.upsert_materials.push((
        MaterialId(1),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [0.22, 0.82, 0.38, 1.0],
            roughness: 0.28,
            ..Default::default()
        }),
    ));
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(1),
        mesh_id: MeshId(1),
        material_id: MaterialId(1),
        ..Default::default()
    });
    delta.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(-0.2, -0.5, -0.8).normalize(),
            color_linear: [1.0; 3],
            intensity_lux: 60_000.0,
            cast_shadows: false,
            shadow_bias: 0.0,
            shadow_normal_bias: 0.0,
            shadow_resolution_hint: 0,
            bulb_radius: 0.03,
        },
    ));
    r3d.apply_scene_delta(&mut gpu, &delta).unwrap();

    let mut taa_q = ViewQuality::ultra_default();
    assert_eq!(taa_q.aa_mode, AaMode::TaaUltra);
    taa_q.shadow_mode = ShadowQualityMode::Off;

    let req = ViewRequest3D {
        view_id: ViewId(0),
        scene_id: SceneId::PRIMARY,
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.0, 0.0, 2.3),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 40.0_f32.to_radians(),
            ortho_half_height: None,
            near: 0.05,
            far: 20.0,
            camera_revision: 1,
        },
        extent_px: Extent2D::new(128, 128),
        quality: taa_q,
        ..Default::default()
    };

    // 1. Encode brand-new viewport into `tx_cancel`, then cancel!
    {
        let tx_cancel = gpu.try_begin_frame().unwrap();
        let res = r3d.encode_view_into_transaction(&mut gpu, &tx_cancel, &req).unwrap();
        assert!(res.is_queued());
        gpu.cancel_frame(tx_cancel);
    }
    assert!(
        r3d.presented_view(&gpu, ViewId(0)).is_none(),
        "cancelled brand-new viewport must NOT publish a cached PresentedView"
    );
    assert_eq!(r3d.total_renders_completed(), 0);

    // 2. Render TAA Sample 0 (committed!) -> `taa_converged == false` (`sample_index == 0`)
    let s0 = match r3d.render_view_offscreen(&mut gpu, &req, true).unwrap() {
        RequestViewResult::Queued(p) => p,
        other => panic!("expected Queued after cancelled initial render, got {other:?}"),
    };
    assert_eq!(s0.timings.taa_sample_index, 0);
    assert!(!s0.taa_converged);

    // 3. Encode TAA Sample 1 into `tx_taa_cancel`, then CANCEL!
    {
        let tx_taa_cancel = gpu.try_begin_frame().unwrap();
        let s1_cancelled = match r3d
            .encode_view_into_transaction(&mut gpu, &tx_taa_cancel, &req)
            .unwrap()
        {
            RequestViewResult::Queued(p) => p,
            other => panic!("expected Queued TAA sample 1, got {other:?}"),
        };
        assert_eq!(s1_cancelled.timings.taa_sample_index, 1);
        gpu.cancel_frame(tx_taa_cancel);
    }

    // Next committed TAA step MUST still be `sample_index == 1` (not 2!), proving history & sample index rolled back!
    let s1 = match r3d.render_view_offscreen(&mut gpu, &req, true).unwrap() {
        RequestViewResult::Queued(p) => p,
        other => panic!("expected Queued TAA sample 1 retry, got {other:?}"),
    };
    assert_eq!(s1.timings.taa_sample_index, 1);

    // Finish remaining 6 TAA samples (indices 2..=7) -> converges cleanly, then Sample 8 hits `Unchanged`!
    for expected_idx in 2..8u32 {
        let step = match r3d.render_view_offscreen(&mut gpu, &req, true).unwrap() {
            RequestViewResult::Queued(p) => p,
            other => panic!("expected Queued TAA sample {expected_idx}, got {other:?}"),
        };
        assert_eq!(step.timings.taa_sample_index, expected_idx);
        assert_eq!(step.taa_converged, expected_idx == 7);
    }
    assert!(r3d.render_view_offscreen(&mut gpu, &req, true).unwrap().is_unchanged());

    let converged_px = gpu
        .readback_texture_rgba8_for_test(r3d.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    let c = sample_pixel(&converged_px, 128, 64, 64);
    assert!(c[1] > 140, "converged TAA green sphere center must be bright: {c:?}");

    // 4. Simulate a failed GPU submission on ViewId(1) -> failed output must be invalidated, not cached!
    let mut req_v1 = req.clone();
    req_v1.view_id = ViewId(1);
    req_v1.quality = ViewQuality::balanced_default();
    let failed_serial = {
        let tx_fail = gpu.try_begin_frame().unwrap();
        let ser = tx_fail.serial();
        assert!(r3d.encode_view_into_transaction(&mut gpu, &tx_fail, &req_v1).unwrap().is_queued());
        gpu.commit_frame(tx_fail, None, true);
        ser
    };
    gpu.ring_mut()
        .mark_completed_with_status(failed_serial, false, None);
    assert!(
        r3d.presented_view(&gpu, ViewId(1)).is_none(),
        "failed GPU submission must invalidate published viewport"
    );
    assert!(
        r3d.render_view_offscreen(&mut gpu, &req_v1, true)
            .unwrap()
            .is_queued(),
        "request after failed GPU submission must re-render rather than returning Unchanged"
    );

    r3d.shutdown(&mut gpu);
}

/// Regression Test 4 (& Viewport Consumer Lease Protection):
/// Submit Frame 1 without waiting (`wait_for_completion = false`), then immediately composite
/// its cached 3D viewport in Frame 2 while Frame 1 is still in flight on the ordered queue.
#[test]
fn p2_04_nonblocking_submit_then_composite_cached_viewport_in_next_frame() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r3d = Renderer3d::new(&mut gpu).unwrap();
    let blit_pso = build_fullscreen_blit_pso(&gpu);

    let mut delta = SceneDelta3D::new(SceneId::PRIMARY, 1);
    delta.create_meshes.push(make_sphere(MeshId(1), 0.7, 24, 16));
    delta.upsert_materials.push((
        MaterialId(1),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [0.15, 0.85, 0.92, 1.0],
            roughness: 0.65,
            ..Default::default()
        }),
    ));
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(1),
        mesh_id: MeshId(1),
        material_id: MaterialId(1),
        ..Default::default()
    });
    delta.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(-0.45, -0.65, -0.60).normalize(),
            color_linear: [1.0; 3],
            intensity_lux: 6_000.0,
            cast_shadows: false,
            shadow_bias: 0.0,
            shadow_normal_bias: 0.0,
            shadow_resolution_hint: 0,
            bulb_radius: 0.03,
        },
    ));
    r3d.apply_scene_delta(&mut gpu, &delta).unwrap();

    let vp_ext = Extent2D::new(128, 128);
    let mk_out = |gpu: &mut NativeGpu| {
        gpu.create_texture(
            TextureDesc {
                extent_px: vp_ext,
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET
                    | TextureUsage::TRANSFER_DST
                    | TextureUsage::TRANSFER_SRC,
                samples: 1,
            },
            false,
        )
        .unwrap()
        .0
    };
    let out_f1 = mk_out(&mut gpu);
    let out_f2 = mk_out(&mut gpu);

    let mut q = ViewQuality::balanced_default();
    q.shadow_mode = ShadowQualityMode::Off;
    let req = ViewRequest3D {
        view_id: ViewId(0),
        scene_id: SceneId::PRIMARY,
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.0, 0.0, 2.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 42.0_f32.to_radians(),
            ortho_half_height: None,
            near: 0.05,
            far: 20.0,
            camera_revision: 1,
        },
        extent_px: vp_ext,
        quality: q,
        ..Default::default()
    };

    // Frame 1 (slot 0): joint 3D render + composite, committed with `wait_for_completion = false`!
    let f1_serial = {
        let tx1 = gpu.try_begin_frame().unwrap();
        let p1 = match r3d.encode_view_into_transaction(&mut gpu, &tx1, &req).unwrap() {
            RequestViewResult::Queued(p) => p,
            other => panic!("expected Queued on Frame 1, got {other:?}"),
        };
        assert_eq!(
            p1.source.ready,
            GpuDependency::SameSubmissionSerial(tx1.serial())
        );
        encode_viewport_sample_pass(&mut gpu, &tx1, &blit_pso, p1.source, out_f1);
        gpu.commit_frame(tx1, None, false).serial
    };

    // Frame 2 (slot 1): immediately start WITHOUT waiting for Frame 1!
    // Hit 3D `CacheHit` AND verify `presented_view` resolves to `OrderedQueueSubmission` (or `CompletedSubmission` if GPU already finished)
    // and validates + composites cleanly into `out_f2`!
    let pinned_view_f1;
    {
        let tx2 = gpu.try_begin_frame().unwrap();
        let p2 = match r3d.encode_view_into_transaction(&mut gpu, &tx2, &req).unwrap() {
            RequestViewResult::Unchanged(p) => p,
            other => panic!("expected Unchanged CacheHit on Frame 2, got {other:?}"),
        };
        assert!(
            matches!(
                p2.source.ready,
                GpuDependency::OrderedQueueSubmission { queue_id, serial }
                    if queue_id == gpu.queue_id() && serial == f1_serial
            ) || p2.source.ready == GpuDependency::CompletedSubmission(f1_serial),
            "unexpected dependency on Frame 2 CacheHit: {:?}",
            p2.source.ready
        );

        let via_presented = r3d.presented_view(&gpu, ViewId(0)).unwrap();
        assert_eq!(via_presented.source.output, p2.source.output);
        pinned_view_f1 = p2.source.output;

        encode_viewport_sample_pass(&mut gpu, &tx2, &blit_pso, via_presented.source, out_f2);
        gpu.commit_frame(tx2, None, true);
    }

    let px1 = gpu.readback_texture_rgba8_for_test(out_f1).unwrap();
    let px2 = gpu.readback_texture_rgba8_for_test(out_f2).unwrap();
    assert_eq!(px1, px2);
    let sphere_center = sample_pixel(&px2, vp_ext.width, 64, 64);
    assert!(
        sphere_center[1] > 140 && sphere_center[2] > 140,
        "composited cached cyan sphere in Frame 2 must be bright: {sphere_center:?}"
    );

    // Pin `pinned_view_f1` with a consumer lease and render 3 new frames with a RED material:
    // the leased cyan target MUST NOT be overwritten while the consumer holds `SampleLeaseId(77)`!
    r3d.notify_consumer_reading(ViewId(0), SampleLeaseId(77));
    let mut red_delta = SceneDelta3D::new(SceneId::PRIMARY, 2);
    red_delta.upsert_materials.push((
        MaterialId(1),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [0.95, 0.12, 0.10, 1.0],
            roughness: 0.25,
            ..Default::default()
        }),
    ));
    r3d.apply_scene_delta(&mut gpu, &red_delta).unwrap();
    for rev in 2..=4u64 {
        let mut r = req.clone();
        r.scene_revision = rev;
        r.camera.camera_revision = rev;
        let res = r3d.render_view_offscreen(&mut gpu, &r, true).unwrap();
        assert_ne!(
            res.presented().unwrap().source.output,
            pinned_view_f1,
            "active consumer lease must prevent overwriting leased SDR slot"
        );
    }
    let pinned_tex = TextureId {
        slot: pinned_view_f1.slot,
        generation: pinned_view_f1.generation,
    };
    let pinned_px = gpu.readback_texture_rgba8_for_test(pinned_tex).unwrap();
    let pc = sample_pixel(&pinned_px, vp_ext.width, 64, 64);
    assert!(
        pc[2] > pc[0].saturating_add(80),
        "leased cyan target must still contain original cyan sphere, got {pc:?}"
    );
    r3d.notify_consumer_completed(ViewId(0), SampleLeaseId(77));

    gpu.destroy_texture_deferred(out_f1).unwrap();
    gpu.destroy_texture_deferred(out_f2).unwrap();
    r3d.shutdown(&mut gpu);
}

/// Regression Tests 5 & 6 (Metal): Destroy 3D mesh/scene/view resources while active/in-flight
/// rendering references them (after initial upload has already completed!), and verify cancelled
/// transactions referencing retired resources clean up without hanging forever.
#[test]
fn p2_05_06_inflight_mesh_and_texture_destruction_and_cancelled_retirement_metal() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r3d = Renderer3d::new(&mut gpu).unwrap();
    let blit_pso = build_fullscreen_blit_pso(&gpu);

    // Frame A (completed!): upload mesh & material so their upload serials are ALREADY completed!
    let mut delta = SceneDelta3D::new(SceneId(10), 1);
    delta.create_meshes.push(make_sphere(MeshId(50), 0.6, 20, 16));
    delta.upsert_materials.push((
        MaterialId(1),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [0.9, 0.7, 0.2, 1.0],
            ..Default::default()
        }),
    ));
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(1),
        mesh_id: MeshId(50),
        material_id: MaterialId(1),
        ..Default::default()
    });
    delta.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(0.0, -0.5, -0.85).normalize(),
            color_linear: [1.0; 3],
            intensity_lux: 60_000.0,
            cast_shadows: false,
            shadow_bias: 0.0,
            shadow_normal_bias: 0.0,
            shadow_resolution_hint: 0,
            bulb_radius: 0.03,
        },
    ));
    r3d.apply_scene_delta(&mut gpu, &delta).unwrap();

    let mut q = ViewQuality::balanced_default();
    q.shadow_mode = ShadowQualityMode::Off;
    let mut req = ViewRequest3D {
        view_id: ViewId(5),
        scene_id: SceneId(10),
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.0, 0.0, 2.2),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 40.0_f32.to_radians(),
            ortho_half_height: None,
            near: 0.05,
            far: 20.0,
            camera_revision: 1,
        },
        extent_px: Extent2D::new(96, 96),
        quality: q,
        ..Default::default()
    };
    r3d.render_view_offscreen(&mut gpu, &req, true).unwrap();
    gpu.wait_for_idle();

    let (out_tex, _) = gpu
        .create_texture(
            TextureDesc {
                extent_px: Extent2D::new(96, 96),
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET
                    | TextureUsage::TRANSFER_DST
                    | TextureUsage::TRANSFER_SRC,
                samples: 1,
            },
            false,
        )
        .unwrap();

    // Frame B: encode 3D draw (camera moved -> fresh draw of MeshId(50)!) + composite into `tx_b`!
    req.camera.camera_revision = 2;
    req.camera.eye = Vec3::new(0.4, 0.2, 2.2);
    let tx_b = gpu.try_begin_frame().unwrap();
    let p_b = match r3d.encode_view_into_transaction(&mut gpu, &tx_b, &req).unwrap() {
        RequestViewResult::Queued(p) => p,
        other => panic!("expected Queued, got {other:?}"),
    };
    encode_viewport_sample_pass(&mut gpu, &tx_b, &blit_pso, p_b.source, out_tex);

    // Destroy scene/mesh/view WHILE `tx_b` is still uncommitted (`Encoded`)!
    // Because they were bound in `tx_b`, their backend allocations MUST NOT retire prematurely!
    r3d.remove_view(&mut gpu, ViewId(5));
    r3d.remove_scene(&mut gpu, SceneId(10));
    assert!(
        gpu.ring().pending_retirement_count() >= 4,
        "resources used in active transaction must remain deferred until GPU completion"
    );

    // Commit `tx_b` on real Metal GPU with `MTL_DEBUG_LAYER=1` and wait: zero validation errors, valid pixels, and 0 pending retirements!
    gpu.commit_frame(tx_b, None, true);
    assert_eq!(gpu.ring().pending_retirement_count(), 0);
    let px = gpu.readback_texture_rgba8_for_test(out_tex).unwrap();
    assert!(mean_luma_region(&px, 96, 36, 36, 60, 60) > 40.0);

    // Scenario 6 on Metal: encode a new view in `tx_cancel`, remove the view during `tx_cancel`,
    // then CANCEL `tx_cancel` without submitting any further frames -> retirements clean up immediately!
    let mut delta2 = SceneDelta3D::new(SceneId(11), 1);
    delta2.create_meshes.push(make_sphere(MeshId(51), 0.5, 16, 12));
    delta2.upsert_parts.push(PartDesc {
        part_id: PartId(1),
        mesh_id: MeshId(51),
        material_id: MaterialId(1),
        ..Default::default()
    });
    r3d.apply_scene_delta(&mut gpu, &delta2).unwrap();
    let mut req_c = req.clone();
    req_c.view_id = ViewId(6);
    req_c.scene_id = SceneId(11);
    {
        let tx_c = gpu.try_begin_frame().unwrap();
        r3d.encode_view_into_transaction(&mut gpu, &tx_c, &req_c).unwrap();
        r3d.remove_view(&mut gpu, ViewId(6));
        r3d.remove_scene(&mut gpu, SceneId(11));
        assert!(gpu.ring().pending_retirement_count() > 0);
        gpu.cancel_frame(tx_c);
    }
    assert_eq!(
        gpu.ring().pending_retirement_count(),
        0,
        "cancelling transaction must release retirements that were only waiting on that transaction"
    );

    gpu.destroy_texture_deferred(out_tex).unwrap();
    r3d.shutdown(&mut gpu);
    gpu.wait_for_idle();
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.registry().active_buffer_count(), 0);
}

/// Regression Test 8: Render multiple views of the same scene within ONE frame transaction,
/// using different cameras, localized per-view culled lights, and distinct shadow configurations.
#[test]
fn p2_08_multi_view_same_scene_distinct_camera_lighting_and_shadows_in_one_frame() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r3d = Renderer3d::new(&mut gpu).unwrap();

    let mut delta = SceneDelta3D::new(SceneId::PRIMARY, 1);
    delta.create_meshes.push(make_floor(MeshId(1), 12.0, 4.0));
    delta.create_meshes.push(make_sphere(MeshId(2), 0.45, 24, 16));
    delta.upsert_materials.push((
        MaterialId(1),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [0.65, 0.65, 0.65, 1.0],
            roughness: 0.75,
            metallic: 0.0,
            double_sided: true,
            ..Default::default()
        }),
    ));
    // Left floor + elevated occluder at x = -6.0
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(1),
        mesh_id: MeshId(1),
        material_id: MaterialId(1),
        world_transform: Mat4::from_translation(Vec3::new(-6.0, 0.0, 0.0)),
        cast_shadows: false,
        receive_shadows: true,
        ..Default::default()
    });
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(2),
        mesh_id: MeshId(2),
        material_id: MaterialId(1),
        world_transform: Mat4::from_translation(Vec3::new(-6.0, 0.9, 0.0)),
        cast_shadows: true,
        receive_shadows: true,
        ..Default::default()
    });
    // Right floor + elevated occluder at x = +6.0
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(3),
        mesh_id: MeshId(1),
        material_id: MaterialId(1),
        world_transform: Mat4::from_translation(Vec3::new(6.0, 0.0, 0.0)),
        cast_shadows: false,
        receive_shadows: true,
        ..Default::default()
    });
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(4),
        mesh_id: MeshId(2),
        material_id: MaterialId(1),
        world_transform: Mat4::from_translation(Vec3::new(6.0, 0.9, 0.0)),
        cast_shadows: true,
        receive_shadows: true,
        ..Default::default()
    });

    // Overhead directional key light casting shadow straight down onto the floor beneath each sphere
    delta.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(0.0, -1.0, -0.05).normalize(),
            color_linear: [1.0, 1.0, 1.0],
            intensity_lux: 75_000.0,
            cast_shadows: true,
            shadow_bias: 0.0006,
            shadow_normal_bias: 0.002,
            shadow_resolution_hint: 2048,
            bulb_radius: 0.03,
        },
    ));
    // Localized RED point light near left sphere (`x = -6.0`, range = 2.5)
    delta.upsert_lights.push((
        LightId(2),
        LightDesc3D::Point {
            position: Vec3::new(-6.0, 0.7, 1.1),
            color_linear: [1.0, 0.05, 0.05],
            intensity_lumens: 4_500.0,
            range: 2.5,
            cast_shadows: false,
            shadow_bias: 0.0,
            shadow_normal_bias: 0.0,
            shadow_resolution_hint: 0,
            bulb_radius: 0.03,
        },
    ));
    // Localized BLUE point light near right sphere (`x = +6.0`, range = 2.5)
    delta.upsert_lights.push((
        LightId(3),
        LightDesc3D::Point {
            position: Vec3::new(6.0, 0.7, 1.1),
            color_linear: [0.05, 0.15, 1.0],
            intensity_lumens: 4_500.0,
            range: 2.5,
            cast_shadows: false,
            shadow_bias: 0.0,
            shadow_normal_bias: 0.0,
            shadow_resolution_hint: 0,
            bulb_radius: 0.03,
        },
    ));
    r3d.apply_scene_delta(&mut gpu, &delta).unwrap();

    let ext = Extent2D::new(192, 144);
    let mut q_soft_2048 = ViewQuality::balanced_default();
    q_soft_2048.shadow_mode = ShadowQualityMode::PcssSoft;
    q_soft_2048.shadow_map_size = 2048;

    let mut q_no_shadows = ViewQuality::balanced_default();
    q_no_shadows.shadow_mode = ShadowQualityMode::Off;

    let mut q_hard_512 = ViewQuality::balanced_default();
    q_hard_512.shadow_mode = ShadowQualityMode::Pcf3x3;
    q_hard_512.shadow_map_size = 512;

    let req_v0 = ViewRequest3D {
        view_id: ViewId(0),
        scene_id: SceneId::PRIMARY,
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(-6.0, 0.65, 2.5),
            target: Vec3::new(-6.0, 0.35, 0.0),
            up: Vec3::Y,
            fov_y_rad: 42.0_f32.to_radians(),
            ortho_half_height: None,
            near: 0.05,
            far: 30.0,
            camera_revision: 1,
        },
        extent_px: ext,
        quality: q_soft_2048,
        ..Default::default()
    };
    let req_v1 = ViewRequest3D {
        view_id: ViewId(1),
        scene_id: SceneId::PRIMARY,
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(6.0, 0.65, 2.5),
            target: Vec3::new(6.0, 0.35, 0.0),
            up: Vec3::Y,
            fov_y_rad: 42.0_f32.to_radians(),
            ortho_half_height: None,
            near: 0.05,
            far: 30.0,
            camera_revision: 1,
        },
        extent_px: ext,
        quality: q_no_shadows,
        ..Default::default()
    };
    let req_v2 = ViewRequest3D {
        view_id: ViewId(2),
        quality: q_hard_512,
        ..req_v0.clone()
    };

    // Encode ALL THREE views in ONE single `FrameTransaction`!
    {
        let tx = gpu.try_begin_frame().unwrap();
        assert!(r3d.encode_view_into_transaction(&mut gpu, &tx, &req_v0).unwrap().is_queued());
        assert!(r3d.encode_view_into_transaction(&mut gpu, &tx, &req_v1).unwrap().is_queued());
        assert!(r3d.encode_view_into_transaction(&mut gpu, &tx, &req_v2).unwrap().is_queued());
        gpu.commit_frame(tx, None, true);
    }
    assert_eq!(
        r3d.scene_shadow_renders(SceneId::PRIMARY),
        2,
        "2048 and 512 shadow configs render once each without thrashing"
    );

    let px_v0 = gpu
        .readback_texture_rgba8_for_test(r3d.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    let px_v1 = gpu
        .readback_texture_rgba8_for_test(r3d.view_sdr_texture(ViewId(1)).unwrap())
        .unwrap();

    // Sphere front face: View 0 must have strong RED dominance, View 1 must have strong BLUE dominance!
    let v0_sphere = sample_pixel(&px_v0, ext.width, 96, 46);
    let v1_sphere = sample_pixel(&px_v1, ext.width, 96, 46);
    assert!(
        v0_sphere[0] > v0_sphere[2].saturating_add(25),
        "View 0 sphere must retain left red point light without View 1 clobbering light_indices: {v0_sphere:?}"
    );
    assert!(
        v1_sphere[2] > v1_sphere[0].saturating_add(25),
        "View 1 sphere must receive right blue point light: {v1_sphere:?}"
    );

    // Floor directly under sphere vs lit side floor:
    // View 0 (`PcssSoft`) MUST be significantly darker under the sphere than View 1 (`ShadowQualityMode::Off`)!
    let v0_under = mean_luma_region(&px_v0, ext.width, 90, 100, 102, 112);
    let v0_side = mean_luma_region(&px_v0, ext.width, 28, 100, 44, 112);
    let v1_under = mean_luma_region(&px_v1, ext.width, 90, 100, 102, 112);
    assert!(
        v0_side - v0_under > 20.0,
        "View 0 must preserve cast shadow under sphere (side={v0_side:.1}, under={v0_under:.1})"
    );
    assert!(
        v1_under > v0_under + 20.0,
        "View 1 (shadows Off) must remain unshadowed under sphere (v1_under={v1_under:.1}, v0_under={v0_under:.1})"
    );

    // Orbit cameras in Frame 2 -> BOTH `2048` and `512` shadow atlases remain resident with 0 shadow re-renders!
    let mut r0_b = req_v0.clone();
    let mut r2_b = req_v2.clone();
    r0_b.camera.camera_revision = 2;
    r0_b.camera.eye.x = -5.7;
    r2_b.camera.camera_revision = 2;
    r2_b.camera.eye.x = -5.7;
    {
        let tx2 = gpu.try_begin_frame().unwrap();
        assert!(r3d.encode_view_into_transaction(&mut gpu, &tx2, &r0_b).unwrap().is_queued());
        assert!(r3d.encode_view_into_transaction(&mut gpu, &tx2, &r2_b).unwrap().is_queued());
        gpu.commit_frame(tx2, None, true);
    }
    assert_eq!(
        r3d.scene_shadow_renders(SceneId::PRIMARY),
        2,
        "coexisting 2048 & 512 shadow atlases must not re-render on pure camera orbit"
    );

    r3d.shutdown(&mut gpu);
}

/// Regression Test 9: Exercise multiple in-flight frame slots with continuous dynamic mesh,
/// material, shadow, and camera updates without blocking every frame.
#[test]
fn p2_09_multiple_inflight_frame_slots_with_dynamic_updates() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut r3d = Renderer3d::new(&mut gpu).unwrap();
    let blit_pso = build_fullscreen_blit_pso(&gpu);

    let sphere = make_sphere(MeshId(1), 0.55, 20, 14);
    let base_pos = sphere.streams.positions.clone();

    let mut init = SceneDelta3D::new(SceneId::PRIMARY, 1);
    init.create_meshes.push(sphere);
    init.upsert_materials.push((
        MaterialId(1),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [0.9, 0.2, 0.2, 1.0],
            roughness: 0.65,
            ..Default::default()
        }),
    ));
    init.upsert_parts.push(PartDesc {
        part_id: PartId(1),
        mesh_id: MeshId(1),
        material_id: MaterialId(1),
        ..Default::default()
    });
    init.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(-0.45, -0.65, -0.60).normalize(),
            color_linear: [1.0; 3],
            intensity_lux: 6_000.0,
            cast_shadows: true,
            shadow_bias: 0.0005,
            shadow_normal_bias: 0.002,
            shadow_resolution_hint: 512,
            bulb_radius: 0.03,
        },
    ));
    r3d.apply_scene_delta(&mut gpu, &init).unwrap();

    let ext = Extent2D::new(128, 128);
    let mut out_textures = Vec::with_capacity(6);
    for _ in 0..6 {
        let (t, _) = gpu
            .create_texture(
                TextureDesc {
                    extent_px: ext,
                    format: TextureFormat::Bgra8UnormSrgb,
                    usage: TextureUsage::RENDER_TARGET
                        | TextureUsage::TRANSFER_DST
                        | TextureUsage::TRANSFER_SRC,
                    samples: 1,
                },
                false,
            )
            .unwrap();
        out_textures.push(t);
    }

    let palette: [[f32; 4]; 6] = [
        [0.95, 0.15, 0.15, 1.0],
        [0.15, 0.92, 0.20, 1.0],
        [0.15, 0.35, 0.95, 1.0],
        [0.95, 0.85, 0.15, 1.0],
        [0.90, 0.20, 0.90, 1.0],
        [0.15, 0.90, 0.90, 1.0],
    ];

    let mut q = ViewQuality::balanced_default();
    q.shadow_map_size = 512;

    for (frame_idx, &col) in palette.iter().enumerate() {
        let rev = (frame_idx + 2) as u64;
        let shift_x = (frame_idx as f32 - 2.5) * 0.06;
        let moved: Vec<[f32; 3]> = base_pos
            .iter()
            .map(|&[x, y, z]| [x + shift_x, y, z])
            .collect();

        let mut d = SceneDelta3D::new(SceneId::PRIMARY, rev);
        d.update_meshes.push(MeshUpdate {
            mesh_id: MeshId(1),
            topology_revision: 1,
            vertex_revision: rev,
            positions: Some(moved),
            normals: None,
            tangents: None,
            color0: None,
            uv1: None,
            surface_attrs: None,
            fiber_attrs: None,
            bounds: Aabb3::EMPTY,
        });
        d.upsert_materials.push((
            MaterialId(1),
            MaterialDesc::Standard(StandardMaterialDesc {
                base_color: col,
                roughness: 0.65,
                ..Default::default()
            }),
        ));
        r3d.apply_scene_delta(&mut gpu, &d).unwrap();

        let tx = match gpu.try_begin_frame() {
            Ok(tx) => tx,
            Err(GpuError::WouldBlock) => {
                gpu.wait_for_next_slot_if_blocking();
                gpu.try_begin_frame().unwrap()
            }
            Err(e) => panic!("unexpected begin_frame error: {e}"),
        };

        let req = ViewRequest3D {
            view_id: ViewId(0),
            scene_id: SceneId::PRIMARY,
            scene_revision: rev,
            camera: CameraDesc {
                eye: Vec3::new(0.0, 0.0, 2.2),
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_rad: 40.0_f32.to_radians(),
                ortho_half_height: None,
                near: 0.05,
                far: 20.0,
                camera_revision: rev,
            },
            extent_px: ext,
            quality: q,
            ..Default::default()
        };
        let p = match r3d.encode_view_into_transaction(&mut gpu, &tx, &req).unwrap() {
            RequestViewResult::Queued(p) => p,
            other => panic!("expected Queued on dynamic frame {frame_idx}, got {other:?}"),
        };
        encode_viewport_sample_pass(&mut gpu, &tx, &blit_pso, p.source, out_textures[frame_idx]);

        // Non-blocking submit keeping both frame ring slots overlapping!
        gpu.commit_frame(tx, None, false);
    }

    gpu.wait_for_idle();
    assert_eq!(
        r3d.mesh_upload_counts().1,
        1,
        "6 dynamic vertex updates must never re-upload static index buffer"
    );

    // Verify Frame 0 (Red), Frame 1 (Green), and Frame 2 (Blue) each captured their own uncorrupted color!
    let px0 = gpu.readback_texture_rgba8_for_test(out_textures[0]).unwrap();
    let px1 = gpu.readback_texture_rgba8_for_test(out_textures[1]).unwrap();
    let px2 = gpu.readback_texture_rgba8_for_test(out_textures[2]).unwrap();
    let c0 = sample_pixel(&px0, 128, 64, 64);
    let c1 = sample_pixel(&px1, 128, 64, 64);
    let c2 = sample_pixel(&px2, 128, 64, 64);
    assert!(
        c0[0] > c0[1].saturating_add(50) && c0[0] > c0[2].saturating_add(50),
        "F0 red={c0:?}"
    );
    assert!(
        c1[1] > c1[0].saturating_add(50) && c1[1] > c1[2].saturating_add(50),
        "F1 green={c1:?}"
    );
    assert!(
        c2[2] > c2[0].saturating_add(50) && c2[2] > c2[1].saturating_add(30),
        "F2 blue={c2:?}"
    );

    for t in out_textures {
        gpu.destroy_texture_deferred(t).unwrap();
    }
    r3d.shutdown(&mut gpu);
}

/// Regression Test 10: Verify 3D renderer shutdown releases all owned GPU resources and deferred
/// retirements without affecting other renderer instances sharing the same `NativeGpu`.
#[test]
fn p2_10_multi_renderer3d_coexistence_and_deterministic_shutdown() {
    let mut gpu = NativeGpu::create_system_default().unwrap();

    let mut r3d_a = Renderer3d::new(&mut gpu).unwrap();
    let mut r3d_b = Renderer3d::new(&mut gpu).unwrap();

    let setup_scene = |r3d: &mut Renderer3d, gpu: &mut NativeGpu, base_color: [f32; 4]| {
        let mut d = SceneDelta3D::new(SceneId::PRIMARY, 1);
        d.create_meshes.push(make_sphere(MeshId(1), 0.6, 16, 12));
        d.upsert_materials.push((
            MaterialId(1),
            MaterialDesc::Standard(StandardMaterialDesc {
                base_color,
                roughness: 0.65,
                ..Default::default()
            }),
        ));
        d.upsert_parts.push(PartDesc {
            part_id: PartId(1),
            mesh_id: MeshId(1),
            material_id: MaterialId(1),
            ..Default::default()
        });
        d.upsert_lights.push((
            LightId(1),
            LightDesc3D::Directional {
                direction: Vec3::new(-0.45, -0.65, -0.60).normalize(),
                color_linear: [1.0; 3],
                intensity_lux: 6_000.0,
                cast_shadows: false,
                shadow_bias: 0.0,
                shadow_normal_bias: 0.0,
                shadow_resolution_hint: 0,
                bulb_radius: 0.03,
            }),
        );
        r3d.apply_scene_delta(gpu, &d).unwrap();
    };

    setup_scene(&mut r3d_a, &mut gpu, [0.95, 0.2, 0.2, 1.0]);
    setup_scene(&mut r3d_b, &mut gpu, [0.2, 0.9, 0.3, 1.0]);

    let mut q = ViewQuality::balanced_default();
    q.shadow_mode = ShadowQualityMode::Off;
    let req = ViewRequest3D {
        view_id: ViewId(0),
        scene_id: SceneId::PRIMARY,
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.0, 0.0, 2.2),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 40.0_f32.to_radians(),
            ortho_half_height: None,
            near: 0.05,
            far: 20.0,
            camera_revision: 1,
        },
        extent_px: Extent2D::new(96, 96),
        quality: q,
        ..Default::default()
    };

    r3d_a.render_view_offscreen(&mut gpu, &req, false).unwrap();
    r3d_b.render_view_offscreen(&mut gpu, &req, true).unwrap();

    // Shut down `r3d_a` (also verify idempotent `shutdown_in_place` + `shutdown`) while `r3d_b` remains active!
    r3d_a.shutdown_in_place(&mut gpu);
    r3d_a.shutdown(&mut gpu);
    gpu.wait_for_idle();

    let mut req_b2 = req.clone();
    req_b2.camera.camera_revision = 2;
    assert!(r3d_b.render_view_offscreen(&mut gpu, &req_b2, true).unwrap().is_queued());
    let px_b = gpu
        .readback_texture_rgba8_for_test(r3d_b.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    let center_b = sample_pixel(&px_b, 96, 48, 48);
    assert!(
        center_b[1] > center_b[0].saturating_add(50)
            && center_b[1] > center_b[2].saturating_add(40),
        "instance B green sphere={center_b:?}"
    );

    r3d_b.shutdown(&mut gpu);
    gpu.wait_for_idle();

    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.registry().active_buffer_count(), 0);
    assert_eq!(gpu.registry().total_texture_bytes(), 0);
    assert_eq!(gpu.registry().total_buffer_bytes(), 0);
    assert_eq!(gpu.ring().pending_retirement_count(), 0);
}
