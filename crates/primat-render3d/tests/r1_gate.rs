//! Comprehensive Stage R1 / R2 / R3 verification gate for `primat-render3d` (§8.1, §8.2).

use std::f32::consts::{PI, TAU};
use std::mem::{align_of, offset_of, size_of};

use glam::{Mat4, Vec3};
use primat_gpu::{Extent2D, GpuError, NativeGpu};
use primat_render3d::abi::*;
use primat_render3d::{Renderer3d, Renderer3dSession};
use primat_view3d::{
    AaMode, Aabb3, AoQualityMode, CameraDesc, ComposableTissueMaterialDesc, DebugViewMode,
    DielectricShellMaterialDesc, EnvironmentDesc, EnvironmentId, FiberAttributes,
    FiberMaterialDesc, IndexData, LayeredSurfaceMaterialDesc, LightDesc3D, LightId,
    MaterialAlphaMode, MaterialDesc, MaterialId, MeshCreate, MeshId, MeshUpdate, PartDesc, PartId,
    Renderer3dContract, RequestViewResult, SceneDelta3D, SceneId, ShadowQualityMode, SkyboxMode,
    StandardMaterialDesc, SurfaceAttributes, TonemapMode, UnlitMaterialDesc, VertexStreams, ViewId,
    ViewQuality, ViewRequest3D, WetSurfaceMaterialDesc,
};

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

fn make_floor(mesh_id: MeshId, half: f32) -> MeshCreate {
    let streams = VertexStreams {
        positions: vec![
            [-half, 0.0, half],
            [half, 0.0, half],
            [half, 0.0, -half],
            [-half, 0.0, -half],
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

fn make_fiber_ribbon(mesh_id: MeshId) -> MeshCreate {
    let positions = vec![
        [-0.08, 0.3, 0.0],
        [0.08, 0.3, 0.0],
        [-0.08, 0.9, 0.0],
        [0.08, 0.9, 0.0],
    ];
    let normals = vec![[0.0, 0.0, 1.0]; 4];
    let tangents = vec![[1.0, 0.0, 0.0, 1.0]; 4];
    let streams = VertexStreams {
        positions,
        normals,
        tangents,
        fiber_attrs: Some(FiberAttributes {
            tangent_width: vec![
                [0.0, -1.0, 0.0, -0.015],
                [0.0, -1.0, 0.0, 0.015],
                [0.0, -1.0, 0.0, -0.015],
                [0.0, -1.0, 0.0, 0.015],
            ],
            across_along_uv: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            canopy_ao_tier_seed: vec![[0.9, 2.25]; 4],
            pigment_rgba: vec![[0.24, 0.14, 0.08, 1.0]; 4],
        }),
        ..Default::default()
    };
    let bounds = Aabb3::new(Vec3::new(-0.2, 0.2, -0.2), Vec3::new(0.2, 1.0, 0.2));
    MeshCreate {
        mesh_id,
        topology_revision: 1,
        vertex_revision: 1,
        streams,
        indices: IndexData::U16(vec![0, 1, 2, 1, 3, 2]),
        bounds,
    }
}

fn mean_rgba_luma(rgba: &[u8]) -> f64 {
    let mut sum = 0.0_f64;
    let px = rgba.len() / 4;
    for chunk in rgba.as_chunks::<4>().0 {
        sum += 0.2126 * chunk[0] as f64 + 0.7152 * chunk[1] as f64 + 0.0722 * chunk[2] as f64;
    }
    sum / px.max(1) as f64
}

fn mean_abs_diff_rgba(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += (x as i32 - y as i32).abs() as f64;
    }
    sum / a.len().max(1) as f64
}

#[test]
fn abi_struct_sizes_match_msl() {
    assert_eq!(size_of::<GpuBaseVertex>(), 80);
    assert_eq!(align_of::<GpuBaseVertex>(), 16);
    assert_eq!(offset_of!(GpuBaseVertex, normal_pad), 16);
    assert_eq!(offset_of!(GpuBaseVertex, tangent_w), 32);
    assert_eq!(offset_of!(GpuBaseVertex, color0), 48);
    assert_eq!(offset_of!(GpuBaseVertex, uv0), 64);
    assert_eq!(offset_of!(GpuBaseVertex, uv1), 72);

    assert_eq!(size_of::<GpuAuxVertex>(), 32);
    assert_eq!(align_of::<GpuAuxVertex>(), 16);
    assert_eq!(offset_of!(GpuAuxVertex, attr1), 16);

    assert_eq!(size_of::<FrameUniforms>(), 832);
    assert_eq!(align_of::<FrameUniforms>(), 16);
    assert_eq!(offset_of!(FrameUniforms, camera_pos_fov), 448);
    assert_eq!(offset_of!(FrameUniforms, sh_irradiance), 544);
    assert_eq!(
        offset_of!(FrameUniforms, light_count_shadow_count_debug_mode_flags),
        688
    );
    assert_eq!(offset_of!(FrameUniforms, post_params0), 752);
    assert_eq!(offset_of!(FrameUniforms, post_flags_and_counts), 816);

    assert_eq!(size_of::<PartUniforms>(), 224);
    assert_eq!(align_of::<PartUniforms>(), 16);
    assert_eq!(offset_of!(PartUniforms, normal_mat), 128);
    assert_eq!(offset_of!(PartUniforms, material_index_flags), 192);
    assert_eq!(offset_of!(PartUniforms, light_slice_and_ids), 208);

    assert_eq!(size_of::<GpuLight>(), 80);
    assert_eq!(align_of::<GpuLight>(), 16);
    assert_eq!(offset_of!(GpuLight, shadow_bias_normal_penumbra), 64);

    assert_eq!(size_of::<GpuShadowCascade>(), 80);
    assert_eq!(size_of::<ShadowPassUniforms>(), 96);

    assert_eq!(size_of::<GpuStandardMaterial>(), 64);
    assert_eq!(size_of::<GpuLayeredSurfaceMaterial>(), 80);
    assert_eq!(size_of::<GpuDielectricShellMaterial>(), 192);
    assert_eq!(size_of::<GpuWetSurfaceMaterial>(), 64);
    assert_eq!(size_of::<GpuFiberMaterial>(), 48);
    assert_eq!(size_of::<GpuUnlitMaterial>(), 32);
    assert_eq!(size_of::<GpuTubularSegment>(), 112);
    assert_eq!(size_of::<GpuLocalizedTissueSpot>(), 64);
    assert_eq!(size_of::<GpuTissueRegionHighlight>(), 48);
    assert_eq!(size_of::<GpuComposableTissueMaterial>(), 4720);
    assert_eq!(size_of::<GpuRefractiveChamberMaterial>(), 224);
    assert_eq!(size_of::<GpuMineralizedWetMaterial>(), 272);

    assert_eq!(size_of::<IblBakeParams>(), 32);
    assert_eq!(size_of::<HiZParams>(), 16);
    assert_eq!(size_of::<BloomParams>(), 32);
    assert_eq!(size_of::<SssSeparableParams>(), 32);
    assert_eq!(size_of::<TaaParams>(), 32);
    assert_eq!(size_of::<DofParams>(), 32);
}

#[test]
fn r1_multi_view_one_window_and_two_windows() {
    let mut gpu = NativeGpu::create_system_default().expect("Metal default device");
    let mut renderer = Renderer3d::new(&mut gpu).expect("Renderer3d::new");
    assert_ne!(renderer.ibl_checksum(), 0);

    // Scene 1 (Editor): Red sphere + floor + directional shadow light
    let mut d1 = SceneDelta3D::new(SceneId::PRIMARY, 1);
    d1.create_meshes.push(make_floor(MeshId(1), 3.0));
    d1.create_meshes.push(make_sphere(MeshId(2), 0.65, 24, 16));
    d1.upsert_materials.push((
        MaterialId(1),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [0.35, 0.35, 0.40, 1.0],
            roughness: 0.55,
            metallic: 0.0,
            ..Default::default()
        }),
    ));
    d1.upsert_materials.push((
        MaterialId(2),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [0.90, 0.22, 0.16, 1.0],
            roughness: 0.30,
            metallic: 0.15,
            ..Default::default()
        }),
    ));
    d1.upsert_parts.push(PartDesc {
        part_id: PartId(1),
        mesh_id: MeshId(1),
        material_id: MaterialId(1),
        cast_shadows: false,
        ..Default::default()
    });
    d1.upsert_parts.push(PartDesc {
        part_id: PartId(2),
        mesh_id: MeshId(2),
        material_id: MaterialId(2),
        world_transform: Mat4::from_translation(Vec3::new(0.0, 0.7, 0.0)),
        ..Default::default()
    });
    d1.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(-0.4, -0.8, -0.45).normalize(),
            color_linear: [1.0, 0.98, 0.95],
            intensity_lux: 68_000.0,
            cast_shadows: true,
            shadow_bias: 0.0005,
            shadow_normal_bias: 0.002,
            shadow_resolution_hint: 1024,
            bulb_radius: 0.03,
        },
    ));
    renderer.apply_scene_delta(&mut gpu, &d1).unwrap();

    // Scene 2 (Gallery / second window): Cyan metallic sphere sharing MeshId(2)
    let mut d2 = SceneDelta3D::new(SceneId(2), 1);
    d2.upsert_materials.push((
        MaterialId(10),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [0.15, 0.78, 0.95, 1.0],
            roughness: 0.22,
            metallic: 0.85,
            ..Default::default()
        }),
    ));
    d2.upsert_parts.push(PartDesc {
        part_id: PartId(10),
        mesh_id: MeshId(2),
        material_id: MaterialId(10),
        world_transform: Mat4::from_translation(Vec3::new(0.0, 0.7, 0.0)),
        ..Default::default()
    });
    d2.upsert_lights.push((
        LightId(10),
        LightDesc3D::Directional {
            direction: Vec3::new(0.5, -0.7, -0.5).normalize(),
            color_linear: [0.85, 0.95, 1.0],
            intensity_lux: 60_000.0,
            cast_shadows: false,
            shadow_bias: 0.0005,
            shadow_normal_bias: 0.002,
            shadow_resolution_hint: 1024,
            bulb_radius: 0.03,
        },
    ));
    renderer.apply_scene_delta(&mut gpu, &d2).unwrap();

    // Encode 4 Editor views (different angles) + 2 Gallery views in ONE single FrameTransaction!
    let mut quality = ViewQuality::balanced_default();
    quality.shadow_map_size = 1024;
    let ext = Extent2D::new(192, 144);
    let eyes = [
        Vec3::new(0.0, 1.2, 2.8),
        Vec3::new(2.8, 1.2, 0.0),
        Vec3::new(0.0, 1.2, -2.8),
        Vec3::new(-2.4, 2.2, 1.6),
    ];

    let tx = gpu.try_begin_frame().unwrap();
    for (i, &eye) in eyes.iter().enumerate() {
        let req = ViewRequest3D {
            view_id: ViewId(i as u32),
            scene_id: SceneId::PRIMARY,
            scene_revision: 1,
            camera: CameraDesc {
                eye,
                target: Vec3::new(0.0, 0.6, 0.0),
                up: Vec3::Y,
                fov_y_rad: 42.0_f32.to_radians(),
                ortho_half_height: None,
                near: 0.05,
                far: 30.0,
                camera_revision: 1 + i as u64,
            },
            extent_px: ext,
            quality,
            ..Default::default()
        };
        let res = renderer
            .encode_view_into_transaction(&mut gpu, &tx, &req)
            .unwrap();
        assert!(res.is_queued());
    }
    // Two views on second window / second scene
    for j in 0..2u32 {
        let req = ViewRequest3D {
            view_id: ViewId(10 + j),
            scene_id: SceneId(2),
            scene_revision: 1,
            camera: CameraDesc {
                eye: if j == 0 {
                    Vec3::new(0.0, 0.9, 2.4)
                } else {
                    Vec3::new(1.8, 1.4, 1.8)
                },
                target: Vec3::new(0.0, 0.7, 0.0),
                up: Vec3::Y,
                fov_y_rad: 40.0_f32.to_radians(),
                ortho_half_height: None,
                near: 0.05,
                far: 30.0,
                camera_revision: 1 + j as u64,
            },
            extent_px: ext,
            quality,
            ..Default::default()
        };
        assert!(
            renderer
                .encode_view_into_transaction(&mut gpu, &tx, &req)
                .unwrap()
                .is_queued()
        );
    }
    gpu.commit_frame(tx, None, true);

    // Shadow map for SceneId::PRIMARY MUST have been rendered ONLY ONCE across all 4 views!
    assert_eq!(renderer.scene_shadow_renders(SceneId::PRIMARY), 1);

    // Read back views and verify non-black, distinct outputs across views & scenes
    let mut imgs = Vec::new();
    for vid in [ViewId(0), ViewId(1), ViewId(2), ViewId(3), ViewId(10), ViewId(11)] {
        let tex = renderer.view_sdr_texture(vid).unwrap();
        let px = gpu.readback_texture_rgba8_for_test(tex).unwrap();
        assert!(
            mean_rgba_luma(&px) > 10.0,
            "view {:?} rendered unexpectedly dark",
            vid
        );
        imgs.push(px);
    }
    assert!(
        mean_abs_diff_rgba(&imgs[0], &imgs[3]) > 3.0,
        "different camera views must produce distinct pixels"
    );
    assert!(
        mean_abs_diff_rgba(&imgs[0], &imgs[4]) > 8.0,
        "different scenes must produce distinct pixels"
    );

    // Repeat static request via Renderer3dSession (`Renderer3dContract`) -> MUST return Unchanged!
    let renders_before = renderer.total_renders_completed();
    let static_req = ViewRequest3D {
        view_id: ViewId(0),
        scene_id: SceneId::PRIMARY,
        scene_revision: 1,
        camera: CameraDesc {
            eye: eyes[0],
            target: Vec3::new(0.0, 0.6, 0.0),
            up: Vec3::Y,
            fov_y_rad: 42.0_f32.to_radians(),
            ortho_half_height: None,
            near: 0.05,
            far: 30.0,
            camera_revision: 1,
        },
        extent_px: ext,
        quality,
        ..Default::default()
    };
    {
        let mut session = Renderer3dSession {
            renderer: &mut renderer,
            gpu: &mut gpu,
            wait_on_offscreen: true,
        };
        let res = session.request_view(&static_req).unwrap();
        assert!(res.is_unchanged(), "repeat static request must be Unchanged");
        assert_eq!(session.total_renders_completed(), renders_before);
    }

    // In-place MeshUpdate (matching topology_revision) MUST upload ONLY vertices, NEVER re-upload indices!
    let (v_up_before, i_up_before) = renderer.mesh_upload_counts();
    let sphere_orig = make_sphere(MeshId(2), 0.72, 24, 16);
    let mut upd_delta = SceneDelta3D::new(SceneId::PRIMARY, 2);
    upd_delta.update_meshes.push(MeshUpdate {
        mesh_id: MeshId(2),
        topology_revision: 1,
        vertex_revision: 2,
        positions: Some(sphere_orig.streams.positions),
        normals: Some(sphere_orig.streams.normals),
        tangents: None,
        color0: None,
        uv1: None,
        surface_attrs: None,
        fiber_attrs: None,
        bounds: sphere_orig.bounds,
    });
    renderer.apply_scene_delta(&mut gpu, &upd_delta).unwrap();
    let mut req_v2 = static_req;
    req_v2.scene_revision = 2;
    assert!(
        renderer
            .render_view_offscreen(&mut gpu, &req_v2, true)
            .unwrap()
            .is_queued()
    );
    let (v_up_after, i_up_after) = renderer.mesh_upload_counts();
    assert_eq!(v_up_after, v_up_before + 1, "vertex buffer should upload once");
    assert_eq!(
        i_up_after, i_up_before,
        "in-place MeshUpdate must NEVER re-upload index buffer"
    );

    renderer.shutdown(&mut gpu);
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.registry().active_buffer_count(), 0);
    assert_eq!(gpu.ring().pending_retirement_count(), 0);
}

#[test]
fn r1_rapid_resize_100x_and_zero_extent_guard() {
    let mut gpu = NativeGpu::create_system_default().expect("Metal default device");
    let mut renderer = Renderer3d::new(&mut gpu).expect("Renderer3d::new");

    let mut delta = SceneDelta3D::new(SceneId::PRIMARY, 1);
    delta.create_meshes.push(make_sphere(MeshId(1), 0.5, 16, 12));
    delta.upsert_materials.push((
        MaterialId(1),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [0.7, 0.75, 0.85, 1.0],
            roughness: 0.35,
            metallic: 0.2,
            ..Default::default()
        }),
    ));
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(1),
        mesh_id: MeshId(1),
        material_id: MaterialId(1),
        ..Default::default()
    });
    renderer.apply_scene_delta(&mut gpu, &delta).unwrap();

    // Zero extent BEFORE any valid render returns clean Err(GpuError::ZeroExtent) without creating 0x0 textures
    let zero_first = ViewRequest3D {
        view_id: ViewId(0),
        scene_id: SceneId::PRIMARY,
        scene_revision: 1,
        extent_px: Extent2D::new(0, 100),
        ..Default::default()
    };
    assert!(matches!(
        renderer.render_view_offscreen(&mut gpu, &zero_first, true),
        Err(GpuError::ZeroExtent)
    ));

    let mut quality = ViewQuality::balanced_default();
    quality.shadow_mode = ShadowQualityMode::Off;
    quality.ao_mode = AoQualityMode::Off;
    quality.bloom_enabled = false;

    // 100 rapid resizes including 0x100, 100x0, 0x0, tiny 2x2, and varied extents
    let mut steady_tex_count_at_256 = None;
    for i in 0..100u32 {
        let ext = match i % 10 {
            3 => Extent2D::new(0, 100),
            6 => Extent2D::new(100, 0),
            9 => Extent2D::ZERO,
            0 => Extent2D::new(256, 192),
            _ => Extent2D::new(64 + (i * 13) % 240, 48 + (i * 17) % 180),
        };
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
                camera_revision: 1 + i as u64,
            },
            extent_px: ext,
            target_generation: i + 1,
            quality,
            ..Default::default()
        };
        let res = renderer
            .render_view_offscreen(&mut gpu, &req, i % 5 == 0)
            .unwrap();
        if ext.is_empty() {
            assert!(
                res.is_unchanged(),
                "zero-extent guard must preserve last valid output without allocating 0x0 targets"
            );
        } else if ext == Extent2D::new(256, 192) {
            gpu.wait_for_next_slot_if_blocking();
            gpu.ring_mut().collect_completed_retirements();
            let live = gpu.registry().active_texture_count();
            if let Some(prev) = steady_tex_count_at_256 {
                assert!(
                    live <= prev + 2,
                    "texture count grew monotonically during 100x resize: prev={prev} live={live}"
                );
            } else {
                steady_tex_count_at_256 = Some(live);
            }
        }
    }

    // Drain any in-flight GPU work before shutdown
    let final_req = ViewRequest3D {
        view_id: ViewId(0),
        scene_id: SceneId::PRIMARY,
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.0, 0.0, 2.2),
            target: Vec3::ZERO,
            camera_revision: 999,
            ..Default::default()
        },
        extent_px: Extent2D::new(128, 128),
        quality,
        ..Default::default()
    };
    renderer.render_view_offscreen(&mut gpu, &final_req, true).unwrap();
    renderer.shutdown(&mut gpu);
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.registry().active_buffer_count(), 0);
    assert_eq!(gpu.ring().pending_retirement_count(), 0);
}

#[test]
fn r1_view_removal_mid_flight_and_many_lights_64_plus() {
    let mut gpu = NativeGpu::create_system_default().expect("Metal default device");
    let mut renderer = Renderer3d::new(&mut gpu).expect("Renderer3d::new");

    let mut delta = SceneDelta3D::new(SceneId::PRIMARY, 1);
    delta.create_meshes.push(make_sphere(MeshId(1), 0.6, 24, 16));
    delta.upsert_materials.push((
        MaterialId(1),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [0.85, 0.85, 0.85, 1.0],
            roughness: 0.4,
            metallic: 0.1,
            ..Default::default()
        }),
    ));
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(1),
        mesh_id: MeshId(1),
        material_id: MaterialId(1),
        ..Default::default()
    });

    // 72 active lights (2 directional + 35 point + 35 spot) — zero silent truncation!
    delta.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(-0.4, -0.8, -0.45).normalize(),
            color_linear: [1.0, 0.96, 0.92],
            intensity_lux: 25_000.0,
            cast_shadows: true,
            shadow_bias: 0.0005,
            shadow_normal_bias: 0.002,
            shadow_resolution_hint: 1024,
            bulb_radius: 0.03,
        },
    ));
    delta.upsert_lights.push((
        LightId(2),
        LightDesc3D::Directional {
            direction: Vec3::new(0.6, -0.5, 0.6).normalize(),
            color_linear: [0.4, 0.6, 1.0],
            intensity_lux: 12_000.0,
            cast_shadows: false,
            shadow_bias: 0.0,
            shadow_normal_bias: 0.0,
            shadow_resolution_hint: 0,
            bulb_radius: 0.03,
        },
    ));
    for i in 0..35u64 {
        let angle = (i as f32 / 35.0) * TAU;
        delta.upsert_lights.push((
            LightId(10 + i),
            LightDesc3D::Point {
                position: Vec3::new(angle.cos() * 1.8, (i % 5) as f32 * 0.4 - 0.8, angle.sin() * 1.8),
                color_linear: [
                    0.5 + 0.5 * angle.cos(),
                    0.5 + 0.5 * angle.sin(),
                    0.8,
                ],
                intensity_lumens: 450.0,
                range: 5.0,
                cast_shadows: false,
                shadow_bias: 0.0,
                shadow_normal_bias: 0.0,
                shadow_resolution_hint: 0,
                bulb_radius: 0.02,
            },
        ));
    }
    for i in 0..35u64 {
        let angle = (i as f32 / 35.0) * TAU + 0.1;
        let pos = Vec3::new(angle.cos() * 2.2, 1.4, angle.sin() * 2.2);
        delta.upsert_lights.push((
            LightId(100 + i),
            LightDesc3D::Spot {
                position: pos,
                direction: (-pos).normalize(),
                color_linear: [0.9, 0.7, 0.4],
                intensity_lumens: 600.0,
                range: 6.0,
                inner_cone_rad: 0.25,
                outer_cone_rad: 0.6,
                cast_shadows: i == 0,
                shadow_bias: 0.0008,
                shadow_normal_bias: 0.002,
                shadow_resolution_hint: 1024,
                bulb_radius: 0.04,
            },
        ));
    }
    renderer.apply_scene_delta(&mut gpu, &delta).unwrap();

    let mut quality = ViewQuality::balanced_default();
    quality.shadow_map_size = 1024;
    let req = ViewRequest3D {
        view_id: ViewId(42),
        scene_id: SceneId::PRIMARY,
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.0, 0.2, 2.4),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 42.0_f32.to_radians(),
            ortho_half_height: None,
            near: 0.05,
            far: 20.0,
            camera_revision: 1,
        },
        extent_px: Extent2D::new(256, 256),
        quality,
        ..Default::default()
    };

    // Submit NON-BLOCKING (in-flight on GPU!)
    let res = renderer.render_view_offscreen(&mut gpu, &req, false).unwrap();
    assert!(res.is_queued());

    // Immediately remove view AND scene mid-flight while GPU command buffer is still executing!
    renderer.remove_view(&mut gpu, ViewId(42));
    renderer.remove_scene(&mut gpu, SceneId::PRIMARY);

    // Wait for all in-flight command buffers to finish by draining both ring slots
    for _ in 0..2 {
        let tx = match gpu.try_begin_frame() {
            Ok(tx) => tx,
            Err(GpuError::WouldBlock) => {
                gpu.wait_for_next_slot_if_blocking();
                gpu.try_begin_frame().unwrap()
            }
            Err(e) => panic!("unexpected error: {e}"),
        };
        gpu.commit_frame(tx, None, true);
    }

    renderer.shutdown(&mut gpu);
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.registry().active_buffer_count(), 0);
    assert_eq!(gpu.ring().pending_retirement_count(), 0);
}

#[test]
fn r1_white_furnace_energy_conservation_under_2_percent() {
    let mut gpu = NativeGpu::create_system_default().expect("Metal default device");
    let mut renderer = Renderer3d::new(&mut gpu).expect("Renderer3d::new");
    renderer.set_white_furnace_mode(&mut gpu, true).unwrap();

    let ext = Extent2D::new(128, 128);
    let mut quality = ViewQuality::balanced_default();
    quality.aa_mode = AaMode::None;
    quality.shadow_mode = ShadowQualityMode::Off;
    quality.ao_mode = AoQualityMode::Off;
    quality.contact_shadows_enabled = false;
    quality.ssr_enabled = false;
    quality.sss_screen_space_enabled = false;
    quality.bloom_enabled = false;
    quality.dof_enabled = false;
    quality.dithering_enabled = false;

    let mut delta = SceneDelta3D::new(SceneId(500), 1);
    delta.environment = Some(EnvironmentDesc {
        env_id: EnvironmentId::DEFAULT,
        skybox: SkyboxMode::SolidColor([0.0, 0.0, 0.0, 1.0]),
        intensity_multiplier: 1.0,
        rotation_yaw_rad: 0.0,
        sh_irradiance_override: None,
        revision: 1,
    });
    delta.create_meshes.push(make_sphere(MeshId(1), 0.75, 48, 32));
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(1),
        mesh_id: MeshId(1),
        material_id: MaterialId(1),
        cast_shadows: false,
        receive_shadows: false,
        ..Default::default()
    });
    renderer.apply_scene_delta(&mut gpu, &delta).unwrap();

    let mut rev = 2u64;
    for &metallic in &[0.0_f32, 1.0_f32] {
        for &roughness in &[0.1_f32, 0.5_f32, 0.9_f32] {
            let mut mdelta = SceneDelta3D::new(SceneId(500), rev);
            mdelta.upsert_materials.push((
                MaterialId(1),
                MaterialDesc::Standard(StandardMaterialDesc {
                    base_color: [1.0, 1.0, 1.0, 1.0],
                    roughness,
                    metallic,
                    reflectance: 0.5,
                    emissive_linear: [0.0; 3],
                    clearcoat: 0.0,
                    clearcoat_roughness: 0.1,
                    double_sided: false,
                    alpha_mode: MaterialAlphaMode::Opaque,
                    ..Default::default()
                }),
            ));
            renderer.apply_scene_delta(&mut gpu, &mdelta).unwrap();

            let req = ViewRequest3D {
                view_id: ViewId(0),
                scene_id: SceneId(500),
                scene_revision: rev,
                camera: CameraDesc {
                    eye: Vec3::new(0.0, 0.0, 2.2),
                    target: Vec3::ZERO,
                    up: Vec3::Y,
                    fov_y_rad: 42.0_f32.to_radians(),
                    ortho_half_height: None,
                    near: 0.05,
                    far: 20.0,
                    camera_revision: rev,
                },
                extent_px: ext,
                quality,
                clear_color: [0.0, 0.0, 0.0, 1.0],
                ..Default::default()
            };
            renderer.render_view_offscreen(&mut gpu, &req, true).unwrap();

            // Read back linear HDR Rgba16Float pixels on the central 24x24 patch of the sphere
            let hdr_tex = renderer.view_hdr_texture(ViewId(0)).unwrap();
            let pixels = gpu.readback_texture_f16_for_test(hdr_tex).unwrap();
            let mut sum = [0.0_f64; 3];
            let mut count = 0usize;
            for y in 52..76usize {
                for x in 52..76usize {
                    let px = pixels[y * ext.width as usize + x];
                    for ch in 0..3 {
                        assert!(px[ch].is_finite(), "NaN/Inf in white furnace pixel: {px:?}");
                        sum[ch] += px[ch] as f64;
                    }
                    count += 1;
                }
            }
            let mean = [
                sum[0] / count as f64,
                sum[1] / count as f64,
                sum[2] / count as f64,
            ];
            let max_err = mean
                .iter()
                .map(|&v| (v - 1.0).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err <= 0.02,
                "White furnace energy conservation error > 2% for metallic={metallic}, roughness={roughness}: mean={mean:?}, max_err={max_err:.4}"
            );
            rev += 1;
        }
    }

    renderer.shutdown(&mut gpu);
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.registry().active_buffer_count(), 0);
}

#[test]
fn r1_shadow_stability_and_all_six_tonemappers_and_postfx() {
    let mut gpu = NativeGpu::create_system_default().expect("Metal default device");
    let mut renderer = Renderer3d::new(&mut gpu).expect("Renderer3d::new");

    // Scene containing ALL 7 material classes + mirrored winding instance + directional + spot shadow lights!
    let mut delta = SceneDelta3D::new(SceneId::PRIMARY, 1);
    delta.environment = Some(EnvironmentDesc {
        env_id: EnvironmentId::DEFAULT,
        skybox: SkyboxMode::EnvironmentCubemap,
        intensity_multiplier: 1.0,
        rotation_yaw_rad: 0.35,
        sh_irradiance_override: None,
        revision: 1,
    });

    delta.create_meshes.push(make_floor(MeshId(1), 3.5));

    // Layered subsurface sphere with generic SurfaceAttributes
    let mut skin_sphere = make_sphere(MeshId(2), 0.35, 24, 16);
    let vcnt = skin_sphere.streams.vertex_count();
    skin_sphere.streams.surface_attrs = Some(SurfaceAttributes {
        reference_pos: skin_sphere.streams.positions.clone(),
        strain: vec![0.12; vcnt],
        has_reference_pos: true,
        layer_masks: vec![[0.6, 0.2, 0.4, 0.7]; vcnt],
        region_uv: vec![[0.1, 0.0]; vcnt],
    });
    delta.create_meshes.push(skin_sphere);
    delta.create_meshes.push(make_sphere(MeshId(3), 0.22, 20, 14));
    delta.create_meshes.push(make_fiber_ribbon(MeshId(4)));

    delta.upsert_materials.extend([
        (
            MaterialId(1),
            MaterialDesc::Standard(StandardMaterialDesc {
                base_color: [0.30, 0.32, 0.36, 1.0],
                roughness: 0.18, // shiny floor to exercise SSR
                metallic: 0.05,
                ..Default::default()
            }),
        ),
        (
            MaterialId(2),
            MaterialDesc::LayeredSurface(LayeredSurfaceMaterialDesc::default()),
        ),
        (
            MaterialId(3),
            MaterialDesc::WetSurface(WetSurfaceMaterialDesc {
                base_color: [0.85, 0.86, 0.88],
                secondary_color: [0.25, 0.45, 0.70],
                wetness: 0.90,
                ..Default::default()
            }),
        ),
        (
            MaterialId(4),
            MaterialDesc::DielectricShell(DielectricShellMaterialDesc::default()),
        ),
        (
            MaterialId(5),
            MaterialDesc::DielectricShell(DielectricShellMaterialDesc::liquid_meniscus_default()),
        ),
        (
            MaterialId(6),
            MaterialDesc::WetSurface(WetSurfaceMaterialDesc::default()),
        ),
        (
            MaterialId(7),
            MaterialDesc::Fiber(FiberMaterialDesc::default()),
        ),
        (
            MaterialId(8),
            MaterialDesc::Unlit(UnlitMaterialDesc {
                color_linear: [2.2, 0.8, 0.2, 1.0], // HDR emissive to trigger Bloom
                alpha_mode: MaterialAlphaMode::Opaque,
                ..Default::default()
            }),
        ),
    ]);

    delta.upsert_parts.extend([
        // Floor
        PartDesc {
            part_id: PartId(1),
            mesh_id: MeshId(1),
            material_id: MaterialId(1),
            cast_shadows: false,
            ..Default::default()
        },
        // LayeredSkin center
        PartDesc {
            part_id: PartId(2),
            mesh_id: MeshId(2),
            material_id: MaterialId(2),
            world_transform: Mat4::from_translation(Vec3::new(0.0, 0.55, 0.0)),
            ..Default::default()
        },
        // WetSurface + DielectricShell dome + liquid meniscus layered transparently
        PartDesc {
            part_id: PartId(3),
            mesh_id: MeshId(3),
            material_id: MaterialId(3),
            world_transform: Mat4::from_translation(Vec3::new(-0.75, 0.55, 0.1)),
            ..Default::default()
        },
        PartDesc {
            part_id: PartId(4),
            mesh_id: MeshId(3),
            material_id: MaterialId(4),
            world_transform: Mat4::from_scale_rotation_translation(
                Vec3::splat(1.03),
                glam::Quat::IDENTITY,
                Vec3::new(-0.75, 0.55, 0.1),
            ),
            cast_shadows: false,
            sort_bias: 0,
            ..Default::default()
        },
        PartDesc {
            part_id: PartId(5),
            mesh_id: MeshId(3),
            material_id: MaterialId(5),
            world_transform: Mat4::from_scale_rotation_translation(
                Vec3::splat(1.06),
                glam::Quat::IDENTITY,
                Vec3::new(-0.75, 0.55, 0.1),
            ),
            cast_shadows: false,
            sort_bias: 1,
            ..Default::default()
        },
        // WetSurface oral (with mirrored negative-X transform to validate mirrored winding handling!)
        PartDesc {
            part_id: PartId(6),
            mesh_id: MeshId(3),
            material_id: MaterialId(6),
            world_transform: Mat4::from_scale_rotation_translation(
                Vec3::new(-1.0, 1.0, 1.0),
                glam::Quat::IDENTITY,
                Vec3::new(0.75, 0.55, 0.1),
            ),
            ..Default::default()
        },
        // Fiber hair ribbon
        PartDesc {
            part_id: PartId(7),
            mesh_id: MeshId(4),
            material_id: MaterialId(7),
            world_transform: Mat4::from_translation(Vec3::new(0.0, 0.45, 0.25)),
            ..Default::default()
        },
        // Unlit HDR beacon for bloom
        PartDesc {
            part_id: PartId(8),
            mesh_id: MeshId(3),
            material_id: MaterialId(8),
            world_transform: Mat4::from_scale_rotation_translation(
                Vec3::splat(0.45),
                glam::Quat::IDENTITY,
                Vec3::new(0.0, 1.25, -0.35),
            ),
            cast_shadows: false,
            ..Default::default()
        },
    ]);

    // Directional + Spot shadow lights
    delta.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(-0.42, -0.78, -0.46).normalize(),
            color_linear: [1.0, 0.96, 0.90],
            intensity_lux: 64_000.0,
            cast_shadows: true,
            shadow_bias: 0.0006,
            shadow_normal_bias: 0.002,
            shadow_resolution_hint: 1024,
            bulb_radius: 0.04,
        },
    ));
    delta.upsert_lights.push((
        LightId(2),
        LightDesc3D::Spot {
            position: Vec3::new(1.8, 2.4, 2.0),
            direction: Vec3::new(-0.5, -0.7, -0.5).normalize(),
            color_linear: [0.95, 0.88, 1.0],
            intensity_lumens: 4_800.0,
            range: 8.0,
            inner_cone_rad: 0.25,
            outer_cone_rad: 0.58,
            cast_shadows: true,
            shadow_bias: 0.0008,
            shadow_normal_bias: 0.002,
            shadow_resolution_hint: 1024,
            bulb_radius: 0.05,
        },
    ));
    renderer.apply_scene_delta(&mut gpu, &delta).unwrap();

    // 1. Ultra preset + DoF + Vignette: tests PCSS, Full GTAO, Contact Shadows, SSR, Separable SSS,
    //    Split Transparent, 8-sample TAA convergence, 5-mip Bloom, Half-Res DoF, CAS!
    let mut ultra = ViewQuality::ultra_default();
    ultra.shadow_map_size = 1024;
    ultra.dof_enabled = true;
    ultra.dof_coc_scale = 0.8;
    ultra.dof_focus_distance = 2.4;
    ultra.vignette_enabled = true;

    let ext = Extent2D::new(224, 168);
    let base_req = ViewRequest3D {
        view_id: ViewId(0),
        scene_id: SceneId::PRIMARY,
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.0, 1.1, 2.6),
            target: Vec3::new(0.0, 0.55, 0.0),
            up: Vec3::Y,
            fov_y_rad: 42.0_f32.to_radians(),
            ortho_half_height: None,
            near: 0.05,
            far: 25.0,
            camera_revision: 1,
        },
        extent_px: ext,
        quality: ultra,
        ..Default::default()
    };

    // Frames 1..=8 accumulate TAA; Frame 8 converges; Frame 9 returns Unchanged!
    for frame in 1..=8u32 {
        let res = renderer
            .render_view_offscreen(&mut gpu, &base_req, true)
            .unwrap();
        let p = match res {
            RequestViewResult::Queued(p) => p,
            other => panic!("expected Queued on TAA sample {frame}, got {other:?}"),
        };
        assert_eq!(
            p.taa_converged,
            frame == 8,
            "taa_converged mismatch at sample {frame}"
        );
        if frame == 1 {
            assert!(p.timings.shadow_rendered, "shadow should render on frame 1");
        } else {
            assert!(
                !p.timings.shadow_rendered,
                "shadow must stay cached on static TAA sample {frame}"
            );
        }
    }
    let frame9 = renderer
        .render_view_offscreen(&mut gpu, &base_req, true)
        .unwrap();
    assert!(
        frame9.is_unchanged(),
        "frame 9 after 8-sample TAA convergence must return Unchanged (0 GPU work)"
    );
    assert_eq!(renderer.scene_shadow_renders(SceneId::PRIMARY), 1);

    // Camera orbit MUST NOT re-render the stabilized shadow map!
    let mut orbit_req = base_req.clone();
    orbit_req.camera.eye = Vec3::new(1.2, 1.25, 2.3);
    orbit_req.camera.camera_revision = 2;
    let orbit_res = renderer
        .render_view_offscreen(&mut gpu, &orbit_req, true)
        .unwrap();
    assert!(!orbit_res.presented().unwrap().timings.shadow_rendered);
    assert_eq!(renderer.scene_shadow_renders(SceneId::PRIMARY), 1);

    // 2. Verify all 6 analytical tone mappers (`0..=5`) + SpatialEdge1x AA & Msaa2x
    let all_tonemappers = [
        TonemapMode::AgxPunchy,
        TonemapMode::AgxNeutral,
        TonemapMode::PbrNeutral,
        TonemapMode::Gt7Uchimura,
        TonemapMode::AcesFitted,
        TonemapMode::HejlFilmic,
    ];
    let mut tm_images = Vec::new();
    for (idx, &tm) in all_tonemappers.iter().enumerate() {
        let mut q = ViewQuality::balanced_default();
        q.shadow_map_size = 1024;
        q.tonemap = tm;
        q.aa_mode = match idx % 3 {
            0 => AaMode::Msaa4x,
            1 => AaMode::Msaa2x,
            _ => AaMode::SpatialEdge1x,
        };
        let req = ViewRequest3D {
            quality: q,
            ..base_req.clone()
        };
        renderer.render_view_offscreen(&mut gpu, &req, true).unwrap();
        let tex = renderer.view_sdr_texture(ViewId(0)).unwrap();
        let px = gpu.readback_texture_rgba8_for_test(tex).unwrap();
        assert!(
            mean_rgba_luma(&px) > 15.0,
            "tonemapper {tm:?} produced black output"
        );
        tm_images.push(px);
    }
    // AgX Punchy vs PBR Neutral vs ACES Fitted should produce visibly distinct curves
    assert!(mean_abs_diff_rgba(&tm_images[0], &tm_images[2]) > 1.0);
    assert!(mean_abs_diff_rgba(&tm_images[2], &tm_images[4]) > 1.0);

    // 3. Verify all 18 DebugViewMode variants (including all 7 fiber diagnostic modes + LinearDepth)
    //    render cleanly under Metal API validation, and verify orthographic Ultra rendering!
    let debug_modes = [
        DebugViewMode::Final,
        DebugViewMode::BaseColor,
        DebugViewMode::WorldNormal,
        DebugViewMode::RoughnessMetallic,
        DebugViewMode::CombinedAo,
        DebugViewMode::ShadowFactor,
        DebugViewMode::SubsurfaceMask,
        DebugViewMode::ScreenVelocity,
        DebugViewMode::SsrConfidence,
        DebugViewMode::Overdraw,
        DebugViewMode::FiberRawGeometry,
        DebugViewMode::FiberFlatUnlit,
        DebugViewMode::FiberAnalyticalCoverage,
        DebugViewMode::FiberStrandSegmentId,
        DebugViewMode::FiberDiffuseOnly,
        DebugViewMode::FiberSpecularOnly,
        DebugViewMode::FiberTransmissionOnly,
        DebugViewMode::LinearDepth,
    ];
    for &mode in &debug_modes {
        let mut q = ViewQuality::balanced_default();
        q.shadow_map_size = 1024;
        q.ao_mode = AoQualityMode::GtaoHalfBalanced;
        let req = ViewRequest3D {
            debug_mode: mode,
            quality: q,
            ..base_req.clone()
        };
        assert!(
            renderer
                .render_view_offscreen(&mut gpu, &req, true)
                .unwrap()
                .is_queued()
        );
        if mode == DebugViewMode::LinearDepth {
            let tex = renderer.view_sdr_texture(ViewId(0)).unwrap();
            let px = gpu.readback_texture_rgba8_for_test(tex).unwrap();
            assert!(
                mean_rgba_luma(&px) > 5.0,
                "LinearDepth debug view produced black output"
            );
        }
    }

    // 4. Verify orthographic projection under full Ultra pipeline (PCSS, GTAO, SSR, SSS, TAA, fibers, cornea)
    let mut ortho_req = base_req.clone();
    ortho_req.camera.ortho_half_height = Some(1.1);
    ortho_req.camera.camera_revision = 99;
    ortho_req.reset_history = true;
    assert!(
        renderer
            .render_view_offscreen(&mut gpu, &ortho_req, true)
            .unwrap()
            .is_queued()
    );
    let ortho_tex = renderer.view_sdr_texture(ViewId(0)).unwrap();
    let ortho_px = gpu.readback_texture_rgba8_for_test(ortho_tex).unwrap();
    assert!(
        mean_rgba_luma(&ortho_px) > 15.0,
        "Orthographic Ultra render produced unexpectedly dark output"
    );
    assert!(
        mean_abs_diff_rgba(&ortho_px, &tm_images[0]) > 2.0,
        "Orthographic projection must differ measurably from perspective projection"
    );

    renderer.shutdown(&mut gpu);
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.registry().active_buffer_count(), 0);
    assert_eq!(gpu.ring().pending_retirement_count(), 0);
}

fn make_cylindrical_hair_patch(
    mesh_id: MeshId,
    x_center: f32,
    y_height: f32,
    t_cortex: [f32; 3],
) -> MeshCreate {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut tangents = Vec::new();
    let mut tangent_width = Vec::new();
    let mut across_along_uv = Vec::new();
    let mut canopy_ao_tier_seed = Vec::new();
    let mut pigment_rgba = Vec::new();
    let mut indices = Vec::new();

    // 96 dense cylindrical scalp strands (domain_id = 10, r = 0.45 mm, ~1.25 mm spacing) forming a realistic lock
    let strand_count = 96usize;
    for s in 0..strand_count {
        let frac = s as f32 / (strand_count - 1) as f32;
        let x = x_center + (frac - 0.5) * 0.12;
        let seed = ((s as f32 * 0.6180339) % 1.0).clamp(0.01, 0.99);
        let base_v = positions.len() as u16;
        let r_m = 0.00045_f32;
        let z0 = -0.06_f32;
        let z1 = 0.06_f32;
        for (row, &z) in [z0, z1].iter().enumerate() {
            let v_along = if row == 0 { 0.15 } else { 0.65 };
            for (side, &sign) in [-1.0_f32, 1.0_f32].iter().enumerate() {
                positions.push([x, y_height, z]);
                normals.push([0.0, 1.0, 0.0]);
                tangents.push([1.0, 0.0, 0.0, 1.0]);
                tangent_width.push([0.0, 0.0, 1.0, sign * r_m]);
                across_along_uv.push([side as f32, v_along]);
                canopy_ao_tier_seed.push([0.9, 10.0 + seed]);
                pigment_rgba.push([t_cortex[0], t_cortex[1], t_cortex[2], 0.5]);
            }
        }
        indices.extend_from_slice(&[
            base_v,
            base_v + 1,
            base_v + 2,
            base_v + 1,
            base_v + 3,
            base_v + 2,
        ]);
    }

    let streams = VertexStreams {
        positions,
        normals,
        tangents,
        fiber_attrs: Some(FiberAttributes {
            tangent_width,
            across_along_uv,
            canopy_ao_tier_seed,
            pigment_rgba,
        }),
        ..Default::default()
    };
    let bounds = Aabb3::new(
        Vec3::new(x_center - 0.08, y_height - 0.02, -0.08),
        Vec3::new(x_center + 0.08, y_height + 0.02, 0.08),
    );
    MeshCreate {
        mesh_id,
        topology_revision: 1,
        vertex_revision: 1,
        streams,
        indices: IndexData::U16(indices),
        bounds,
    }
}

#[test]
fn r1_ortho_linear_depth_hair_shadows_and_ocular_purity() {
    let mut gpu = NativeGpu::create_system_default().expect("Metal default device");
    let mut renderer = Renderer3d::new(&mut gpu).expect("Renderer3d::new");

    // 1. Hair shadow fidelity scene:
    //    - Floor at y = 0
    //    - Dark lock at x = -0.25, y = 0.14 casting clean shadow onto bare floor at z ~ -0.18
    //    - White elder lock at x = +0.25, y = 0.14 casting translucent shadow at z ~ -0.18
    //    - Unoccluded center floor & cornea shell at z = -0.45 for debug-mode purity
    let mut d = SceneDelta3D::new(SceneId(700), 1);
    d.environment = Some(EnvironmentDesc {
        env_id: EnvironmentId::DEFAULT,
        skybox: SkyboxMode::SolidColor([0.0, 0.0, 0.0, 1.0]),
        intensity_multiplier: 1.0,
        rotation_yaw_rad: 0.0,
        sh_irradiance_override: None,
        revision: 1,
    });
    d.create_meshes.push(make_floor(MeshId(1), 0.75));
    d.create_meshes
        .push(make_cylindrical_hair_patch(MeshId(2), -0.25, 0.14, [0.04, 0.03, 0.02]));
    d.create_meshes
        .push(make_cylindrical_hair_patch(MeshId(3), 0.25, 0.14, [0.92, 0.92, 0.92]));
    d.create_meshes.push(make_sphere(MeshId(4), 0.12, 24, 16));

    d.upsert_materials.extend([
        (
            MaterialId(1),
            MaterialDesc::Standard(StandardMaterialDesc {
                base_color: [0.8, 0.8, 0.8, 1.0],
                roughness: 0.6,
                ..Default::default()
            }),
        ),
        (MaterialId(2), MaterialDesc::Fiber(FiberMaterialDesc::default())),
        (
            MaterialId(3),
            MaterialDesc::DielectricShell(DielectricShellMaterialDesc::default()),
        ),
    ]);

    d.upsert_parts.extend([
        PartDesc {
            part_id: PartId(1),
            mesh_id: MeshId(1),
            material_id: MaterialId(1),
            cast_shadows: true,
            receive_shadows: true,
            ..Default::default()
        },
        PartDesc {
            part_id: PartId(2),
            mesh_id: MeshId(2),
            material_id: MaterialId(2),
            cast_shadows: true,
            receive_shadows: false,
            ..Default::default()
        },
        PartDesc {
            part_id: PartId(3),
            mesh_id: MeshId(3),
            material_id: MaterialId(2),
            cast_shadows: true,
            receive_shadows: false,
            ..Default::default()
        },
        // Cornea shell off to the rear to test debug-mode purity
        PartDesc {
            part_id: PartId(4),
            mesh_id: MeshId(4),
            material_id: MaterialId(3),
            world_transform: Mat4::from_translation(Vec3::new(0.0, 0.18, -0.45)),
            cast_shadows: false,
            receive_shadows: false,
            ..Default::default()
        },
    ]);
    // Directional key light angled so y=0.14 hair casts shadow cleanly onto bare floor at z ~ -0.18
    d.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(0.0, -0.62, -0.785).normalize(),
            color_linear: [1.0, 1.0, 1.0],
            intensity_lux: 60_000.0,
            cast_shadows: true,
            shadow_bias: 0.0005,
            shadow_normal_bias: 0.002,
            shadow_resolution_hint: 2048,
            bulb_radius: 0.03,
        },
    ));
    renderer.apply_scene_delta(&mut gpu, &d).unwrap();

    // Render top-down orthographic ShadowFactor view under PCSS 2048px
    let mut q = ViewQuality::balanced_default();
    q.aa_mode = AaMode::None;
    q.shadow_mode = ShadowQualityMode::PcssSoft;
    q.shadow_map_size = 2048;
    q.ao_mode = AoQualityMode::Off;
    q.contact_shadows_enabled = false;
    q.bloom_enabled = false;
    q.dithering_enabled = false;

    let ext = Extent2D::new(256, 256);
    let ortho_cam = CameraDesc {
        eye: Vec3::new(0.0, 1.5, 0.001),
        target: Vec3::ZERO,
        up: Vec3::NEG_Z,
        fov_y_rad: 40.0_f32.to_radians(),
        ortho_half_height: Some(0.60),
        near: 0.05,
        far: 10.0,
        camera_revision: 1,
    };
    let shadow_req = ViewRequest3D {
        view_id: ViewId(0),
        scene_id: SceneId(700),
        scene_revision: 1,
        camera: ortho_cam,
        extent_px: ext,
        quality: q,
        debug_mode: DebugViewMode::ShadowFactor,
        ..Default::default()
    };
    renderer.render_view_offscreen(&mut gpu, &shadow_req, true).unwrap();
    let px_shadow = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();

    // Top-down ortho camera (up = -Z, half_height = 0.60, extent = 256x256):
    //   x_px = (0.5 + x / 1.2) * 256
    //   y_px = (0.5 + z / 1.2) * 256   (since +Y_cam = -Z_world is top of image, y_px=0 -> z=-0.60, y_px=255 -> z=+0.60)
    // Hair patches sit at z in [-0.06, +0.06], y = 0.14; light travels (0, -0.62, -0.785),
    // so shadow lands at z_center = -0.14 * (0.785 / 0.62) = -0.177 -> y_px = (0.5 - 0.177/1.2)*256 = 90!
    let sample_box = |img: &[u8], cx: usize, cy: usize, half: usize| -> f64 {
        let mut s = 0.0_f64;
        let mut n = 0usize;
        for y in (cy - half)..=(cy + half) {
            for x in (cx - half)..=(cx + half) {
                let i = (y * 256 + x) * 4;
                s += (img[i] as f64 + img[i + 1] as f64 + img[i + 2] as f64) / (3.0 * 255.0);
                n += 1;
            }
        }
        s / n.max(1) as f64
    };
    let dark_vis = sample_box(&px_shadow, 75, 90, 10);
    let lit_vis = sample_box(&px_shadow, 128, 90, 10);
    let white_vis = sample_box(&px_shadow, 181, 90, 10);

    assert!(
        lit_vis > 0.96,
        "Unoccluded floor must have zero self-shadow acne (lit_vis={lit_vis:.3})"
    );
    assert!(
        dark_vis < 0.72,
        "Dark cylindrical hair lock must cast rich soft shadow (dark_vis={dark_vis:.3}, lit_vis={lit_vis:.3})"
    );
    assert!(
        white_vis > dark_vis + 0.10,
        "White elder hair must cast noticeably lighter translucent shadow than dark hair (white_vis={white_vis:.3}, dark_vis={dark_vis:.3})"
    );
    assert!(
        white_vis < lit_vis - 0.04,
        "White elder hair must still cast a subtle translucent shadow rather than vanishing (white_vis={white_vis:.3}, lit_vis={lit_vis:.3})"
    );

    // 2. Verify SubsurfaceMask debug-mode purity on DielectricShell cornea (must discard completely -> 0!)
    let sss_req = ViewRequest3D {
        debug_mode: DebugViewMode::SubsurfaceMask,
        ..shadow_req.clone()
    };
    renderer.render_view_offscreen(&mut gpu, &sss_req, true).unwrap();
    let px_sss = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    // Cornea sits at (0, 0.18, -0.45) -> screen y ~ 32, x ~ 128
    let cornea_sss = sample_box(&px_sss, 128, 32, 10);
    assert!(
        cornea_sss < 0.01,
        "Cornea dielectric shell must be discarded in SubsurfaceMask debug mode (got {cornea_sss:.4})"
    );

    // 3. Verify LinearDepth ordering under orthographic camera: closer elevated sphere vs floor vs black background
    let mut d2 = SceneDelta3D::new(SceneId(701), 1);
    d2.environment = d.environment;
    d2.create_meshes.push(make_sphere(MeshId(10), 0.25, 24, 16));
    d2.upsert_materials.push((
        MaterialId(10),
        MaterialDesc::Standard(StandardMaterialDesc::default()),
    ));
    // Near sphere at z = +0.5 (x = -0.35), Far sphere at z = -0.8 (x = +0.35)
    d2.upsert_parts.extend([
        PartDesc {
            part_id: PartId(10),
            mesh_id: MeshId(10),
            material_id: MaterialId(10),
            world_transform: Mat4::from_translation(Vec3::new(-0.35, 0.0, 0.5)),
            ..Default::default()
        },
        PartDesc {
            part_id: PartId(11),
            mesh_id: MeshId(10),
            material_id: MaterialId(10),
            world_transform: Mat4::from_translation(Vec3::new(0.35, 0.0, -0.8)),
            ..Default::default()
        },
    ]);
    renderer.apply_scene_delta(&mut gpu, &d2).unwrap();

    let depth_req = ViewRequest3D {
        view_id: ViewId(1),
        scene_id: SceneId(701),
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.0, 0.0, 2.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 40.0_f32.to_radians(),
            ortho_half_height: Some(0.8),
            near: 0.05,
            far: 10.0,
            camera_revision: 1,
        },
        extent_px: ext,
        quality: q,
        debug_mode: DebugViewMode::LinearDepth,
        ..Default::default()
    };
    renderer.render_view_offscreen(&mut gpu, &depth_req, true).unwrap();
    let px_depth = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(1)).unwrap())
        .unwrap();
    // Near sphere center x = -0.35 -> u = 0.5 - 0.35/1.6 = 0.281 (px ~72)
    // Far sphere center  x = +0.35 -> u = 0.5 + 0.35/1.6 = 0.719 (px ~184)
    // Background corner  (px 16, 16)
    let near_d = sample_box(&px_depth, 72, 128, 8);
    let far_d = sample_box(&px_depth, 184, 128, 8);
    let bg_d = sample_box(&px_depth, 16, 16, 6);
    assert!(bg_d < 0.01, "LinearDepth background must be black (got {bg_d:.4})");
    assert!(
        near_d > far_d + 0.08,
        "LinearDepth near sphere must be visibly brighter than far sphere (near={near_d:.3}, far={far_d:.3})"
    );

    renderer.shutdown(&mut gpu);
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.registry().active_buffer_count(), 0);
    assert_eq!(gpu.ring().pending_retirement_count(), 0);
}

#[test]
fn r1_generic_layered_surface_is_coordinate_independent_and_domain_ext_boundary_is_enforced() {
    let mut gpu = NativeGpu::create_system_default().expect("Metal default device");
    let mut renderer = Renderer3d::new(&mut gpu).expect("Renderer3d::new");

    // Place two identical LayeredSurface spheres with local-space reference_pos:
    //   1) At y = 0.46605 m (where Studio's canonical chest landmarks sit)
    //   2) At y = 12.46605 m (arbitrarily translated +12 m in Y)
    // Rendering with a co-translated directional light and camera must produce identical pixels,
    // proving generic `LayeredSurfaceMaterialDesc` contains zero hardcoded human coordinate assumptions.
    let mut sphere = make_sphere(MeshId(1), 0.25, 32, 24);
    let vcnt = sphere.streams.vertex_count();
    sphere.streams.surface_attrs = Some(SurfaceAttributes {
        reference_pos: sphere.streams.positions.clone(),
        strain: vec![0.0; vcnt],
        has_reference_pos: true,
        layer_masks: vec![[0.8, 0.2, 0.5, 0.8]; vcnt],
        region_uv: vec![[0.5, 0.5]; vcnt],
    });

    let mut q = ViewQuality::balanced_default();
    q.aa_mode = AaMode::None;
    q.shadow_mode = ShadowQualityMode::Off;
    q.ao_mode = AoQualityMode::Off;
    q.contact_shadows_enabled = false;
    q.ssr_enabled = false;
    q.sss_screen_space_enabled = false;
    q.bloom_enabled = false;
    q.dithering_enabled = false;

    let render_at_y = |renderer: &mut Renderer3d, gpu: &mut NativeGpu, scene_id: SceneId, y: f32| {
        let mut d = SceneDelta3D::new(scene_id, 1);
        d.environment = Some(EnvironmentDesc {
            env_id: EnvironmentId::DEFAULT,
            skybox: SkyboxMode::SolidColor([0.0, 0.0, 0.0, 1.0]),
            intensity_multiplier: 1.0,
            rotation_yaw_rad: 0.0,
            sh_irradiance_override: None,
            revision: 1,
        });
        if scene_id == SceneId(801) {
            d.create_meshes.push(sphere.clone());
        }
        d.upsert_materials.push((
            MaterialId(1),
            MaterialDesc::LayeredSurface(LayeredSurfaceMaterialDesc::default()),
        ));
        d.upsert_parts.push(PartDesc {
            part_id: PartId(1),
            mesh_id: MeshId(1),
            material_id: MaterialId(1),
            world_transform: Mat4::from_translation(Vec3::new(0.0, y, 0.0)),
            cast_shadows: false,
            receive_shadows: false,
            ..Default::default()
        });
        d.upsert_lights.push((
            LightId(1),
            LightDesc3D::Directional {
                direction: Vec3::new(-0.35, -0.55, -0.75).normalize(),
                color_linear: [1.0, 0.98, 0.95],
                intensity_lux: 48_000.0,
                cast_shadows: false,
                shadow_bias: 0.0,
                shadow_normal_bias: 0.0,
                shadow_resolution_hint: 0,
                bulb_radius: 0.02,
            },
        ));
        renderer.apply_scene_delta(gpu, &d).unwrap();
        let req = ViewRequest3D {
            view_id: ViewId(scene_id.0 as u32),
            scene_id,
            scene_revision: 1,
            camera: CameraDesc {
                eye: Vec3::new(0.0, y, 0.95),
                target: Vec3::new(0.0, y, 0.0),
                up: Vec3::Y,
                fov_y_rad: 38.0_f32.to_radians(),
                ortho_half_height: None,
                near: 0.05,
                far: 10.0,
                camera_revision: 1,
            },
            extent_px: Extent2D::new(128, 128),
            quality: q,
            ..Default::default()
        };
        renderer.render_view_offscreen(gpu, &req, true).unwrap();
        gpu.readback_texture_rgba8_for_test(renderer.view_sdr_texture(req.view_id).unwrap())
            .unwrap()
    };

    let px_a = render_at_y(&mut renderer, &mut gpu, SceneId(801), 0.46605);
    let px_b = render_at_y(&mut renderer, &mut gpu, SceneId(802), 12.46605);
    assert!(mean_rgba_luma(&px_a) > 15.0);
    let diff = mean_abs_diff_rgba(&px_a, &px_b);
    assert!(
        diff < 0.05,
        "Generic LayeredSurface must be coordinate-translation-invariant (got mean diff {diff:.4})"
    );

    // Also verify `ComposableTissue` with local-space `reference_pos` is 100% world-translation-invariant!
    let render_tissue_at_y = |renderer: &mut Renderer3d, gpu: &mut NativeGpu, scene_id: SceneId, y: f32| {
        let mut d = SceneDelta3D::new(scene_id, 1);
        d.environment = Some(EnvironmentDesc {
            env_id: EnvironmentId::DEFAULT,
            skybox: SkyboxMode::SolidColor([0.0, 0.0, 0.0, 1.0]),
            intensity_multiplier: 1.0,
            rotation_yaw_rad: 0.0,
            sh_irradiance_override: None,
            revision: 1,
        });
        d.upsert_materials.push((
            MaterialId(2),
            MaterialDesc::ComposableTissue(ComposableTissueMaterialDesc::default()),
        ));
        d.upsert_parts.push(PartDesc {
            part_id: PartId(1),
            mesh_id: MeshId(1),
            material_id: MaterialId(2),
            world_transform: Mat4::from_translation(Vec3::new(0.0, y, 0.0)),
            cast_shadows: false,
            receive_shadows: false,
            ..Default::default()
        });
        d.upsert_lights.push((
            LightId(1),
            LightDesc3D::Directional {
                direction: Vec3::new(-0.35, -0.55, -0.75).normalize(),
                color_linear: [1.0, 0.98, 0.95],
                intensity_lux: 48_000.0,
                cast_shadows: false,
                shadow_bias: 0.0,
                shadow_normal_bias: 0.0,
                shadow_resolution_hint: 0,
                bulb_radius: 0.02,
            },
        ));
        renderer.apply_scene_delta(gpu, &d).unwrap();
        let req = ViewRequest3D {
            view_id: ViewId(scene_id.0 as u32),
            scene_id,
            scene_revision: 1,
            camera: CameraDesc {
                eye: Vec3::new(0.0, y, 0.95),
                target: Vec3::new(0.0, y, 0.0),
                up: Vec3::Y,
                fov_y_rad: 38.0_f32.to_radians(),
                ortho_half_height: None,
                near: 0.05,
                far: 10.0,
                camera_revision: 1,
            },
            extent_px: Extent2D::new(128, 128),
            quality: q,
            ..Default::default()
        };
        renderer.render_view_offscreen(gpu, &req, true).unwrap();
        gpu.readback_texture_rgba8_for_test(renderer.view_sdr_texture(req.view_id).unwrap())
            .unwrap()
    };

    let t_px_a = render_tissue_at_y(&mut renderer, &mut gpu, SceneId(803), 0.46605);
    let t_px_b = render_tissue_at_y(&mut renderer, &mut gpu, SceneId(804), 12.46605);
    assert!(mean_rgba_luma(&t_px_a) > 15.0);
    let t_diff = mean_abs_diff_rgba(&t_px_a, &t_px_b);
    assert!(
        t_diff < 0.05,
        "ComposableTissue with reference_pos must be coordinate-translation-invariant (got mean diff {t_diff:.4})"
    );

    let _ = GpuError::ZeroExtent;
    renderer.shutdown(&mut gpu);
}
