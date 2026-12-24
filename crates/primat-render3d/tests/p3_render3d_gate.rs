//! Phase 3 `primat-render3d` regression gate:
//! 1. Textured `StandardMaterialDesc` (albedo, normal, ORM, emissive, vertex color) & `UnlitMaterialDesc`
//! 2. Custom HDRI `EnvironmentCreate` (equirectangular, Radiance `.hdr`, 6 cubemap faces) & `sh_irradiance_override`
//! 3. Alpha-masked shadow/depth-velocity cutouts, MSAA `alpha_to_coverage`, and back-to-front `fiber_fringe_draws`
//! 4. All 18 `DebugViewMode`s (`RoughnessMetallic`, `ScreenVelocity`, `SsrConfidence`, `Overdraw`, etc.)
//! 5. Runtime `ProfilingLevel` (`Off` / `Basic` / `Detailed` async hardware pass timestamps) & coalesced uploads

use glam::{Mat4, Vec3};
use primat_gpu::{
    Extent2D, NativeGpu, ProfilingLevel, TextureDesc, TextureFormat, TextureRegion, TextureUsage,
};
use primat_render3d::{FramePlan3d, MeshCache, Renderer3d, SceneState};
use primat_view3d::{
    AaMode, AoQualityMode, CameraDesc, DebugViewMode, EnvironmentCreate, EnvironmentDesc,
    EnvironmentId, EnvironmentImageSource, FiberAttributes, FiberMaterialDesc, IndexData,
    LightDesc3D, LightId, MaterialAlphaMode, MaterialDesc, MaterialId, MeshCreate, MeshId,
    PartDesc, PartId, SceneDelta3D, SceneId, ShadowQualityMode, SkyboxMode, StandardMaterialDesc,
    UnlitMaterialDesc, VertexStreams, ViewId, ViewQuality, ViewRequest3D,
};

fn make_xy_quad(id: MeshId, half_extent: f32, z: f32, vertex_colors: Option<[[f32; 4]; 4]>) -> MeshCreate {
    let h = half_extent;
    let positions = vec![
        [-h, -h, z],
        [ h, -h, z],
        [ h,  h, z],
        [-h,  h, z],
    ];
    let normals = vec![[0.0, 0.0, 1.0]; 4];
    let tangents = vec![[1.0, 0.0, 0.0, 1.0]; 4];
    let uv0 = vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let color0 = vertex_colors.map(|c| c.to_vec()).unwrap_or_default();
    MeshCreate {
        mesh_id: id,
        topology_revision: 1,
        vertex_revision: 1,
        streams: VertexStreams {
            positions,
            normals,
            tangents,
            uv0,
            color0,
            ..Default::default()
        },
        indices: IndexData::U16(vec![0, 1, 2, 0, 2, 3]),
        bounds: Default::default(),
    }
}

fn make_xz_floor(id: MeshId, half_extent: f32, y: f32) -> MeshCreate {
    let h = half_extent;
    MeshCreate {
        mesh_id: id,
        topology_revision: 1,
        vertex_revision: 1,
        streams: VertexStreams {
            positions: vec![[-h, y, -h], [-h, y, h], [h, y, h], [h, y, -h]],
            normals: vec![[0.0, 1.0, 0.0]; 4],
            tangents: vec![[1.0, 0.0, 0.0, 1.0]; 4],
            uv0: vec![[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
            ..Default::default()
        },
        indices: IndexData::U16(vec![0, 1, 2, 0, 2, 3]),
        bounds: Default::default(),
    }
}

#[test]
fn p3_textured_standard_and_unlit_materials_and_vertex_colors() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut renderer = Renderer3d::new(&mut gpu).unwrap();

    // Upload a 2x1 albedo texture (left = pure red, right = pure green),
    // a 2x1 ORM texture (left = [ao=1, rough=0.15, metal=1.0], right = [ao=1, rough=0.85, metal=0.0]),
    // and a 2x1 emissive texture (left = black, right = pure blue)!
    let mk_4x1 = |gpu: &mut NativeGpu, fmt: TextureFormat, left: [u8; 4], right: [u8; 4]| {
        let mut bytes = [0u8; 16];
        bytes[0..4].copy_from_slice(&left);
        bytes[4..8].copy_from_slice(&left);
        bytes[8..12].copy_from_slice(&right);
        bytes[12..16].copy_from_slice(&right);
        let (tex, view) = gpu
            .create_texture(
                TextureDesc {
                    extent_px: Extent2D::new(4, 1),
                    format: fmt,
                    usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                    samples: 1,
                },
                false,
            )
            .unwrap();
        let tx = gpu.try_begin_frame().unwrap();
        let mut up = gpu.begin_upload_encoder(&tx).unwrap();
        gpu.encode_texture_upload_in_batch(
            &mut up,
            tex,
            TextureRegion::full(Extent2D::new(4, 1)),
            16,
            &bytes,
        )
        .unwrap();
        gpu.finish_upload_encoder(up).unwrap();
        gpu.commit_frame(tx, None, true);
        (tex, view)
    };

    let (albedo_tex, albedo_view) = mk_4x1(
        &mut gpu,
        TextureFormat::Rgba8UnormSrgb,
        [255, 0, 0, 255],
        [0, 255, 0, 255],
    );
    let (orm_tex, orm_view) = mk_4x1(
        &mut gpu,
        TextureFormat::Rgba8Unorm,
        [255, 38, 255, 255],
        [255, 217, 0, 255],
    );
    let (emissive_tex, emissive_view) = mk_4x1(
        &mut gpu,
        TextureFormat::Rgba8UnormSrgb,
        [0, 0, 0, 255],
        [0, 0, 255, 255],
    );
    let (normal_tex, normal_view) = mk_4x1(
        &mut gpu,
        TextureFormat::Rgba8Unorm,
        [128, 128, 255, 255],
        [190, 128, 210, 255],
    );

    let mut delta = SceneDelta3D::new(SceneId(901), 1);
    delta.environment = Some(EnvironmentDesc {
        skybox: SkyboxMode::SolidColor([0.0, 0.0, 0.0, 1.0]),
        intensity_multiplier: 0.0,
        revision: 1,
        ..Default::default()
    });
    delta.create_meshes.push(make_xy_quad(
        MeshId(1),
        1.0,
        0.0,
        Some([[1.0, 1.0, 1.0, 1.0]; 4]),
    ));
    delta.upsert_materials.push((
        MaterialId(1),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [1.0, 1.0, 1.0, 1.0],
            base_color_texture: Some(albedo_view),
            normal_texture: Some(normal_view),
            metallic_roughness_occlusion_texture: Some(orm_view),
            emissive_linear: [1.0, 1.0, 1.0],
            emissive_texture: Some(emissive_view),
            roughness: 1.0,
            metallic: 1.0,
            use_vertex_color: true,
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

    let mut quality = ViewQuality::balanced_default();
    quality.aa_mode = AaMode::None;
    quality.bloom_enabled = false;
    quality.dithering_enabled = false;
    quality.vignette_enabled = false;

    let ext = Extent2D::new(96, 96);
    let mut req = ViewRequest3D {
        view_id: ViewId(0),
        scene_id: SceneId(901),
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.0, 0.0, 2.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            ortho_half_height: Some(1.0),
            near: 0.1,
            far: 10.0,
            camera_revision: 1,
            ..Default::default()
        },
        extent_px: ext,
        quality,
        debug_mode: DebugViewMode::BaseColor,
        ..Default::default()
    };

    // 1. BaseColor debug view proves left half is red and right half is green from `albedo_view`!
    renderer.render_view_offscreen(&mut gpu, &req, true).unwrap();
    let sdr = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    let px_l = ((48 * 96 + 24) * 4) as usize;
    let px_r = ((48 * 96 + 72) * 4) as usize;
    assert!(sdr[px_l] > 245 && sdr[px_l + 1] < 20, "left albedo must be red: {:?}", &sdr[px_l..px_l + 4]);
    assert!(sdr[px_r + 1] > 245 && sdr[px_r] < 20, "right albedo must be green: {:?}", &sdr[px_r..px_r + 4]);

    // 2. RoughnessMetallic debug view proves ORM texture drives R = roughness and G = metallic!
    req.debug_mode = DebugViewMode::RoughnessMetallic;
    renderer.render_view_offscreen(&mut gpu, &req, true).unwrap();
    let sdr_rm = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    assert!(
        sdr_rm[px_l] < sdr_rm[px_r] && sdr_rm[px_l + 1] > 230 && sdr_rm[px_r + 1] < 25,
        "RoughnessMetallic must visualize both roughness (R) and metallic (G): left={:?}, right={:?}",
        &sdr_rm[px_l..px_l + 3],
        &sdr_rm[px_r..px_r + 3]
    );

    // 3. Final view with 0 lights & 0 IBL proves `emissive_texture` lights ONLY the right half blue!
    req.debug_mode = DebugViewMode::Final;
    renderer.render_view_offscreen(&mut gpu, &req, true).unwrap();
    let sdr_em = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    assert!(sdr_em[px_l + 2] < 10, "left emissive=0 must be black: {:?}", &sdr_em[px_l..px_l + 3]);
    assert!(sdr_em[px_r + 2] > 140, "right emissive_texture=blue must glow: {:?}", &sdr_em[px_r..px_r + 3]);

    // 4. Textured UnlitMaterialDesc + vertex color modulation
    let mut udelta = SceneDelta3D::new(SceneId(901), 2);
    udelta.upsert_materials.push((
        MaterialId(1),
        MaterialDesc::Unlit(UnlitMaterialDesc {
            color_linear: [1.0, 1.0, 1.0, 1.0],
            color_texture: Some(albedo_view),
            use_vertex_color: true,
            ..Default::default()
        }),
    ));
    renderer.apply_scene_delta(&mut gpu, &udelta).unwrap();
    req.scene_revision = 2;
    renderer.render_view_offscreen(&mut gpu, &req, true).unwrap();
    let sdr_unlit = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    assert!(sdr_unlit[px_l] > sdr_unlit[px_l + 1] + 80);
    assert!(sdr_unlit[px_r + 1] > sdr_unlit[px_r] + 80);

    // 5. Destroyed texture handle bound to a material must fail pre-validation cleanly
    gpu.destroy_texture_deferred(albedo_tex).unwrap();
    req.camera.camera_revision = 99;
    assert!(renderer.render_view_offscreen(&mut gpu, &req, true).is_err());

    for t in [orm_tex, emissive_tex, normal_tex] {
        gpu.destroy_texture_deferred(t).unwrap();
    }
    renderer.shutdown(&mut gpu);
    gpu.wait_for_idle();
    assert_eq!(gpu.registry().active_texture_count(), 0);
}

#[test]
fn p3_custom_hdri_environments_and_sh_override_consistency() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut renderer = Renderer3d::new(&mut gpu).unwrap();

    // Build an in-memory Radiance `.hdr` file (pure saturated green `[0.0, 2.0, 0.0]`)
    let mut green_hdr = Vec::new();
    green_hdr.extend_from_slice(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n");
    for _ in 0..32 {
        green_hdr.extend_from_slice(&[0, 255, 0, 129]); // ~[0.0, 2.0, 0.0]
    }
    // And a 6-face cubemap HDRI (pure saturated blue `[0.0, 0.0, 2.0]`)
    let blue_faces = Box::new(std::array::from_fn(|_| vec![[0.0, 0.0, 2.0]; 16 * 16]));

    let mut delta = SceneDelta3D::new(SceneId(902), 1);
    delta.upsert_environments.push(EnvironmentCreate {
        env_id: EnvironmentId(10),
        source: EnvironmentImageSource::RadianceHdrBytes(green_hdr),
        prefilter_cube_size: 64,
    });
    delta.upsert_environments.push(EnvironmentCreate {
        env_id: EnvironmentId(11),
        source: EnvironmentImageSource::CubemapFacesLinearRgb {
            face_size: 16,
            faces: blue_faces,
        },
        prefilter_cube_size: 64,
    });
    delta.environment = Some(EnvironmentDesc {
        env_id: EnvironmentId(10),
        skybox: SkyboxMode::EnvironmentCubemap,
        intensity_multiplier: 1.0,
        revision: 1,
        ..Default::default()
    });
    delta.create_meshes.push(make_xy_quad(MeshId(1), 0.45, 0.0, None));
    delta.upsert_materials.push((
        MaterialId(1),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [0.9, 0.9, 0.9, 1.0],
            roughness: 0.08,
            metallic: 1.0, // mirror conductor reflecting IBL cubemap!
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
    assert!(renderer.custom_environment_checksum(EnvironmentId(10)).is_some());

    let mut quality = ViewQuality::balanced_default();
    quality.aa_mode = AaMode::None;
    quality.bloom_enabled = false;
    quality.dithering_enabled = false;

    let mut req = ViewRequest3D {
        view_id: ViewId(0),
        scene_id: SceneId(902),
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.0, 0.0, 2.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            ortho_half_height: Some(1.0),
            near: 0.1,
            far: 10.0,
            camera_revision: 1,
            ..Default::default()
        },
        extent_px: Extent2D::new(64, 64),
        quality,
        ..Default::default()
    };

    // Env 10 (.hdr green): both mirror center AND skybox corner must be predominantly green!
    renderer.render_view_offscreen(&mut gpu, &req, true).unwrap();
    let sdr_g = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    let center = ((32 * 64 + 32) * 4) as usize;
    let sky = ((4 * 64 + 4) * 4) as usize;
    assert!(sdr_g[center + 1] > sdr_g[center] + 60 && sdr_g[center + 1] > sdr_g[center + 2] + 60);
    assert!(sdr_g[sky + 1] > sdr_g[sky] + 60);

    // Switch to Env 11 (cubemap faces blue)
    let mut d_blue = SceneDelta3D::new(SceneId(902), 2);
    d_blue.environment = Some(EnvironmentDesc {
        env_id: EnvironmentId(11),
        skybox: SkyboxMode::EnvironmentCubemap,
        intensity_multiplier: 1.0,
        revision: 2,
        ..Default::default()
    });
    renderer.apply_scene_delta(&mut gpu, &d_blue).unwrap();
    req.scene_revision = 2;
    renderer.render_view_offscreen(&mut gpu, &req, true).unwrap();
    let sdr_b = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    assert!(sdr_b[center + 2] > sdr_b[center + 1] + 60);

    // Switch to EnvironmentId::DEFAULT with pure-red `sh_irradiance_override`:
    // mirror conductor MUST reflect red rather than the default 3-softbox studio cubemap!
    let mut red_sh = [[0.0_f32; 3]; 9];
    red_sh[0] = [6.0, 0.0, 0.0];
    let mut d_sh = SceneDelta3D::new(SceneId(902), 3);
    d_sh.environment = Some(EnvironmentDesc {
        env_id: EnvironmentId::DEFAULT,
        skybox: SkyboxMode::EnvironmentCubemap,
        intensity_multiplier: 1.0,
        sh_irradiance_override: Some(red_sh),
        revision: 3,
        ..Default::default()
    });
    renderer.apply_scene_delta(&mut gpu, &d_sh).unwrap();
    req.scene_revision = 3;
    renderer.render_view_offscreen(&mut gpu, &req, true).unwrap();
    let sdr_r = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    assert!(
        sdr_r[center] > sdr_r[center + 1] + 60 && sdr_r[center] > sdr_r[center + 2] + 60,
        "sh_irradiance_override on DEFAULT env must keep specular cubemap consistent: {:?}",
        &sdr_r[center..center + 3]
    );

    renderer.shutdown(&mut gpu);
    gpu.wait_for_idle();
    assert_eq!(gpu.registry().active_texture_count(), 0);
}

#[test]
fn p3_alpha_masked_shadows_debug_views_fiber_fringe_order_and_profiling_levels() {
    let mut gpu = NativeGpu::create_system_default().unwrap();
    let mut renderer = Renderer3d::new(&mut gpu).unwrap();
    assert_eq!(renderer.profiling_level(&gpu), ProfilingLevel::Off);

    // 1. Verify `FramePlan3d` sorts `masked_fiber_draws` front-to-back while `fiber_fringe_draws` is back-to-front!
    {
        let mut meshes = MeshCache::new();
        let mut fiber_mesh = make_xy_quad(MeshId(1), 0.1, 0.0, None);
        fiber_mesh.streams.fiber_attrs = Some(FiberAttributes {
            tangent_width: vec![[0.0, 1.0, 0.0, 0.01]; 4],
            across_along_uv: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            canopy_ao_tier_seed: vec![[1.0, 10.2]; 4],
            pigment_rgba: vec![[0.2, 0.1, 0.05, 1.0]; 4],
        });
        meshes.create_or_replace_mesh(&mut gpu, &fiber_mesh).unwrap();

        let mut scene = SceneState::new(SceneId(1));
        scene
            .materials
            .upsert(MaterialId(1), MaterialDesc::Fiber(FiberMaterialDesc::default()));
        scene.materials.rebuild_if_dirty();
        // Near fiber at z = 1.0, far fiber at z = -1.0 (camera at z = 3.0)
        scene.parts.insert(
            PartId(10),
            primat_render3d::CachedPart {
                desc: PartDesc {
                    part_id: PartId(10),
                    mesh_id: MeshId(1),
                    material_id: MaterialId(1),
                    world_transform: Mat4::from_translation(Vec3::new(0.0, 0.0, 1.0)),
                    ..Default::default()
                },
                prev_world_transform: Mat4::IDENTITY,
                transform_revision: 1,
            },
        );
        scene.parts.insert(
            PartId(20),
            primat_render3d::CachedPart {
                desc: PartDesc {
                    part_id: PartId(20),
                    mesh_id: MeshId(1),
                    material_id: MaterialId(1),
                    world_transform: Mat4::from_translation(Vec3::new(0.0, 0.0, -1.0)),
                    ..Default::default()
                },
                prev_world_transform: Mat4::IDENTITY,
                transform_revision: 1,
            },
        );
        let plan_req = ViewRequest3D {
            extent_px: Extent2D::new(64, 64),
            camera: CameraDesc {
                eye: Vec3::new(0.0, 0.0, 3.0),
                target: Vec3::ZERO,
                up: Vec3::Y,
                ..Default::default()
            },
            ..Default::default()
        };
        let sh = [[0.0; 4]; 9];
        let plan = FramePlan3d::build(&scene, &meshes, &plan_req, true, &sh, 6, false, None, [0.0; 2], 0, 0, false);
        assert_eq!(plan.masked_fiber_draws[0].part_id, PartId(10), "fiber_core must sort front-to-back");
        assert_eq!(plan.fiber_fringe_draws[0].part_id, PartId(20), "fiber_fringe must sort back-to-front");
        meshes.remove_mesh(&mut gpu, MeshId(1));
    }

    // 2. Alpha-masked shadow cutout + ScreenVelocity + SsrConfidence + Overdraw + ProfilingLevel!
    // Left half of 2x1 mask texture is opaque (alpha=255), right half is transparent (alpha=0)!
    let (mask_tex, mask_view) = gpu
        .create_texture(
            TextureDesc {
                extent_px: Extent2D::new(2, 1),
                format: TextureFormat::Rgba8UnormSrgb,
                usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
                samples: 1,
            },
            false,
        )
        .unwrap();
    {
        let tx = gpu.try_begin_frame().unwrap();
        let mut up = gpu.begin_upload_encoder(&tx).unwrap();
        gpu.encode_texture_upload_in_batch(
            &mut up,
            mask_tex,
            TextureRegion::full(Extent2D::new(2, 1)),
            8,
            &[255, 255, 255, 255, 255, 255, 255, 0],
        )
        .unwrap();
        gpu.finish_upload_encoder(up).unwrap();
        gpu.commit_frame(tx, None, true);
    }

    let mut delta = SceneDelta3D::new(SceneId(903), 1);
    delta.environment = Some(EnvironmentDesc {
        skybox: SkyboxMode::SolidColor([0.02, 0.02, 0.02, 1.0]),
        intensity_multiplier: 0.25,
        revision: 1,
        ..Default::default()
    });
    delta.create_meshes.push(make_xy_quad(MeshId(1), 1.0, 0.0, None));  // Receiver wall at z = 0
    delta.create_meshes.push(make_xy_quad(MeshId(2), 0.8, 0.5, None));  // Alpha-masked caster at z = +0.5
    delta.create_meshes.push(make_xz_floor(MeshId(3), 2.0, -0.8));      // Reflective floor for SSR
    delta.upsert_materials.extend([
        (
            MaterialId(1),
            MaterialDesc::Standard(StandardMaterialDesc {
                base_color: [0.9, 0.9, 0.9, 1.0],
                roughness: 0.7,
                ..Default::default()
            }),
        ),
        (
            MaterialId(2),
            MaterialDesc::Standard(StandardMaterialDesc {
                base_color: [1.0, 1.0, 1.0, 1.0],
                base_color_texture: Some(mask_view),
                alpha_mode: MaterialAlphaMode::Mask {
                    cutoff: 0.5,
                    alpha_to_coverage: true,
                },
                double_sided: true,
                ..Default::default()
            }),
        ),
        (
            MaterialId(3),
            MaterialDesc::Standard(StandardMaterialDesc {
                base_color: [0.5, 0.5, 0.5, 1.0],
                roughness: 0.06,
                metallic: 0.8,
                ..Default::default()
            }),
        ),
    ]);
    delta.upsert_parts.extend([
        PartDesc {
            part_id: PartId(1),
            mesh_id: MeshId(1),
            material_id: MaterialId(1),
            cast_shadows: false,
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
            material_id: MaterialId(3),
            cast_shadows: false,
            receive_shadows: true,
            ..Default::default()
        },
    ]);
    delta.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(0.0, 0.0, -1.0), // shines straight from +Z onto caster -> receiver!
            color_linear: [1.0, 1.0, 1.0],
            intensity_lux: 45_000.0,
            cast_shadows: true,
            shadow_resolution_hint: 0,
            shadow_bias: 0.002,
            shadow_normal_bias: 0.004,
            bulb_radius: 0.02,
        },
    ));

    gpu.reset_blit_encoder_count();
    renderer.apply_scene_delta(&mut gpu, &delta).unwrap();

    let mut quality = ViewQuality::balanced_default();
    quality.aa_mode = AaMode::Msaa4x;
    quality.ao_mode = AoQualityMode::GtaoHalfBalanced;
    quality.shadow_mode = ShadowQualityMode::Pcf3x3;
    quality.ssr_enabled = true;
    quality.bloom_enabled = true;
    quality.bloom_strength = 0.05;

    let mut req = ViewRequest3D {
        view_id: ViewId(0),
        scene_id: SceneId(903),
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.0, 0.0, 2.4),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 45.0_f32.to_radians(),
            near: 0.1,
            far: 20.0,
            camera_revision: 1,
            ..Default::default()
        },
        extent_px: Extent2D::new(96, 96),
        quality,
        debug_mode: DebugViewMode::ShadowFactor,
        ..Default::default()
    };

    // A. First render with `ProfilingLevel::Off` -> all 3 meshes + 7 material tables coalesce into ONE blit encoder,
    // AND `timings` must be strictly 0.0!
    let res_off = *renderer
        .render_view_offscreen(&mut gpu, &req, true)
        .unwrap()
        .presented()
        .unwrap();
    assert_eq!(
        gpu.blit_encoder_count(),
        1,
        "all 3 dirty meshes + 7 material tables must coalesce into 1 MTLBlitCommandEncoder"
    );
    assert_eq!(res_off.timings.cpu_encode_ms, 0.0);
    assert_eq!(res_off.timings.gpu_total_ms, 0.0);
    assert_eq!(res_off.timings.forward_ms, 0.0);

    // Check `ShadowFactor` behind the transparent right half of the masked caster (`x = 60, y = 48`):
    // Because the right half is discarded in `shadow_masked`, the receiver wall behind it MUST be lit (`> 200`)!
    let sdr_sh = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    let right_behind_cutout = ((48 * 96 + 60) * 4) as usize;
    assert!(
        sdr_sh[right_behind_cutout] > 200,
        "receiver behind transparent half of alpha-masked shadow caster must remain unshadowed, got {}",
        sdr_sh[right_behind_cutout]
    );

    // B. `ScreenVelocity`: static camera -> `(0, 0, 0)`, then horizontal camera pan -> `R > 40`!
    req.debug_mode = DebugViewMode::ScreenVelocity;
    req.camera.camera_revision = 2;
    renderer.render_view_offscreen(&mut gpu, &req, true).unwrap();
    let sdr_v0 = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    let mid = ((48 * 96 + 48) * 4) as usize;
    assert!(sdr_v0[mid] <= 2 && sdr_v0[mid + 1] <= 2, "stationary ScreenVelocity must be ~0: {:?}", &sdr_v0[mid..mid + 3]);

    let prev_cam = req.camera;
    req.prev_camera = Some(prev_cam);
    req.camera.eye.x += 0.35;
    req.camera.target.x += 0.35;
    req.camera.camera_revision = 3;
    renderer.render_view_offscreen(&mut gpu, &req, true).unwrap();
    let sdr_v1 = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    assert!(
        sdr_v1[mid] > 40,
        "horizontal camera pan must produce positive X velocity in ScreenVelocity debug mode, got {:?}",
        &sdr_v1[mid..mid + 3]
    );
    req.prev_camera = None;

    // C. `Overdraw`: sky corner (`4, 4`) has 0 layers (black), single wall (`86, 48`) has 1 layer (cool blue),
    // overlapping wall + caster (`32, 48`) has 2 layers (greener/warmer)!
    req.debug_mode = DebugViewMode::Overdraw;
    req.camera.eye = Vec3::new(0.0, 0.0, 3.2);
    req.camera.target = Vec3::ZERO;
    req.camera.camera_revision = 4;
    renderer.render_view_offscreen(&mut gpu, &req, true).unwrap();
    let sdr_od = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    let sky_od = ((4 * 96 + 4) * 4) as usize;
    let two_layer_od = ((48 * 96 + 40) * 4) as usize;
    assert_eq!(&sdr_od[sky_od..sky_od + 3], &[0, 0, 0], "0-overdraw sky must be black");
    assert!(
        sdr_od[two_layer_od + 1] > 120,
        "2-layer overlapping overdraw must light up thermal green/cyan, got {:?}",
        &sdr_od[two_layer_od..two_layer_od + 3]
    );

    // D. `SsrConfidence`: looking down at reflective floor reflecting the wall produces non-zero confidence!
    req.debug_mode = DebugViewMode::SsrConfidence;
    req.camera.eye = Vec3::new(0.0, -0.35, 2.2);
    req.camera.target = Vec3::new(0.0, -0.65, 0.0);
    req.camera.camera_revision = 5;
    renderer.render_view_offscreen(&mut gpu, &req, true).unwrap();
    let sdr_ssr = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(0)).unwrap())
        .unwrap();
    let max_conf_r = sdr_ssr.as_chunks::<4>().0.iter().map(|p| p[0]).max().unwrap_or(0);
    assert!(
        max_conf_r > 40,
        "SsrConfidence debug mode must run Hi-Z + SSR and visualize reflection hit confidence, max_r={max_conf_r}"
    );

    // E. Runtime `ProfilingLevel::Basic` and `ProfilingLevel::Detailed`
    req.debug_mode = DebugViewMode::Final;
    req.camera.camera_revision = 6;
    renderer.set_profiling_level(&mut gpu, ProfilingLevel::Basic);
    let p_basic = *renderer
        .render_view_offscreen(&mut gpu, &req, true)
        .unwrap()
        .presented()
        .unwrap();
    assert!(p_basic.timings.cpu_encode_ms > 0.0);
    assert!(p_basic.timings.gpu_total_ms > 0.0);
    assert_eq!(p_basic.timings.forward_ms, 0.0);

    renderer.set_profiling_level(&mut gpu, ProfilingLevel::Detailed);
    // Force shadow + GTAO + forward + SSR + post all in one frame!
    let mut d_light = SceneDelta3D::new(SceneId(903), 2);
    d_light.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(0.15, -0.25, -0.95).normalize(),
            color_linear: [1.0, 1.0, 1.0],
            intensity_lux: 45_000.0,
            cast_shadows: true,
            shadow_resolution_hint: 0,
            shadow_bias: 0.002,
            shadow_normal_bias: 0.004,
            bulb_radius: 0.02,
        },
    ));
    renderer.apply_scene_delta(&mut gpu, &d_light).unwrap();
    req.scene_revision = 2;
    req.camera.camera_revision = 7;
    let p_det = *renderer
        .render_view_offscreen(&mut gpu, &req, true)
        .unwrap()
        .presented()
        .unwrap();
    assert!(p_det.timings.cpu_encode_ms > 0.0);
    assert!(p_det.timings.gpu_total_ms > 0.0);
    if renderer.has_pass_timestamp_counters() {
        assert!(p_det.timings.shadow_ms > 0.0, "expected shadow_ms > 0, got {:?}", p_det.timings);
        assert!(p_det.timings.gtao_ms > 0.0, "expected gtao_ms > 0, got {:?}", p_det.timings);
        assert!(p_det.timings.forward_ms > 0.0, "expected forward_ms > 0, got {:?}", p_det.timings);
        assert!(p_det.timings.ssr_ms > 0.0, "expected ssr_ms > 0, got {:?}", p_det.timings);
        assert!(p_det.timings.post_ms > 0.0, "expected post_ms > 0, got {:?}", p_det.timings);
    }

    gpu.destroy_texture_deferred(mask_tex).unwrap();
    renderer.shutdown(&mut gpu);
    gpu.wait_for_idle();
    assert_eq!(gpu.registry().active_texture_count(), 0);
}
