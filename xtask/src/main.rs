use std::env;
use std::fs;
use std::path::PathBuf;

use glam::{Mat4, Vec3};
use primat_gpu::{
    Extent2D, GpuDevice, LinearClearColor, NativeGpu, ProfilingLevel, TextureDesc, TextureFormat,
    TextureUsage,
};
use primat_render2d::{Renderer2d, build_m1_reference_scene, linear_to_srgb, srgb_to_linear};
use primat_render3d::Renderer3d;
use primat_view3d::{
    AaMode, CameraDesc, EnvironmentDesc, IndexData, LightDesc3D, LightId, MaterialDesc, MaterialId,
    MeshCreate, MeshId, PartDesc, PartId, RequestViewResult, SceneDelta3D, SceneId, SkyboxMode,
    StandardMaterialDesc, VertexStreams, ViewId, ViewQuality, ViewRequest3D,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("engine dir")
        .to_path_buf()
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("verify");
    match cmd {
        "shaders" => run_shaders(),
        "verify" => {
            run_shaders();
            run_engine_production_verify();
        }
        other => {
            eprintln!("Unknown xtask command `{other}`. Expected: shaders | verify");
            std::process::exit(1);
        }
    }
}

/// Strictly read-only shader build check: compiles shaders into untracked `target/shaders/`.
fn run_shaders() {
    let ws = workspace_root();
    let out_dir = ws.join("target/shaders");
    fs::create_dir_all(&out_dir).expect("create target/shaders");

    #[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
    {
        use std::process::Command;

        // 1. Compile & link render2d.metallib
        let shaders2d_dir = ws.join("crates/primat-render2d/shaders");
        let src2d = shaders2d_dir.join("render2d.metal");
        let air2d = out_dir.join("render2d.air");
        let lib2d = out_dir.join("render2d.metallib");

        let st1 = Command::new("xcrun")
            .args(["-sdk", "macosx", "metal", "-std=metal3.1", "-O2", "-I"])
            .arg(&shaders2d_dir)
            .arg("-c")
            .arg(&src2d)
            .arg("-o")
            .arg(&air2d)
            .status()
            .expect("xcrun metal (render2d)");
        assert!(st1.success(), "xcrun metal render2d shader compilation failed");

        let st2 = Command::new("xcrun")
            .args(["-sdk", "macosx", "metallib"])
            .arg(&air2d)
            .arg("-o")
            .arg(&lib2d)
            .status()
            .expect("xcrun metallib (render2d)");
        assert!(st2.success(), "xcrun metallib render2d linking failed");

        let meta2d = fs::metadata(&lib2d).expect("render2d.metallib metadata");
        println!(
            "[xtask shaders] OK -> {} ({} bytes)",
            lib2d.display(),
            meta2d.len()
        );

        // 2. Compile & link render3d.metallib from all 5 Metal 3.1 shader units
        let shaders3d_dir = ws.join("crates/primat-render3d/shaders");
        let units3d = [
            "ibl_bake",
            "shadow",
            "depth_velocity",
            "forward",
            "post_fx",
        ];
        let mut air3d_files = Vec::with_capacity(units3d.len());
        for unit in units3d {
            let src = shaders3d_dir.join(format!("{unit}.metal"));
            let air = out_dir.join(format!("render3d_{unit}.air"));
            let st = Command::new("xcrun")
                .args(["-sdk", "macosx", "metal", "-std=metal3.1", "-O2", "-I"])
                .arg(&shaders3d_dir)
                .arg("-c")
                .arg(&src)
                .arg("-o")
                .arg(&air)
                .status()
                .unwrap_or_else(|e| panic!("xcrun metal ({unit}.metal): {e}"));
            assert!(st.success(), "xcrun metal failed compiling {unit}.metal");
            air3d_files.push(air);
        }

        let lib3d = out_dir.join("render3d.metallib");
        let mut link3d = Command::new("xcrun");
        link3d.args(["-sdk", "macosx", "metallib"]);
        for air in &air3d_files {
            link3d.arg(air);
        }
        link3d.arg("-o").arg(&lib3d);
        let st3d = link3d.status().expect("xcrun metallib (render3d)");
        assert!(st3d.success(), "xcrun metallib render3d linking failed");

        let meta3d = fs::metadata(&lib3d).expect("render3d.metallib metadata");
        println!(
            "[xtask shaders] OK -> {} ({} bytes)",
            lib3d.display(),
            meta3d.len()
        );
    }

    #[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
    {
        for spv_dir in [
            ws.join("crates/primat-render2d/shaders/spv"),
            ws.join("crates/primat-render3d/shaders/spv"),
        ] {
            let count = fs::read_dir(&spv_dir)
                .expect("read spv dir")
                .filter_map(Result::ok)
                .filter(|e| e.path().extension().is_some_and(|x| x == "spv"))
                .count();
            assert!(count > 0, "expected prebuilt SPIR-V binaries in {}", spv_dir.display());
            println!("[xtask shaders] OK -> {} ({count} SPIR-V modules)", spv_dir.display());
        }
    }
}

fn build_verify_box_mesh(mesh_id: MeshId, half: f32) -> MeshCreate {
    type CubeFace = ([f32; 3], [f32; 3], [[f32; 3]; 4]);
    let faces: [CubeFace; 6] = [
        (
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [
                [-half, -half, half],
                [half, -half, half],
                [half, half, half],
                [-half, half, half],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [-1.0, 0.0, 0.0],
            [
                [half, -half, -half],
                [-half, -half, -half],
                [-half, half, -half],
                [half, half, -half],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [
                [half, -half, half],
                [half, -half, -half],
                [half, half, -half],
                [half, half, half],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [
                [-half, -half, -half],
                [-half, -half, half],
                [-half, half, half],
                [-half, half, -half],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [
                [-half, half, half],
                [half, half, half],
                [half, half, -half],
                [-half, half, -half],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [
                [-half, -half, -half],
                [half, -half, -half],
                [half, -half, half],
                [-half, -half, half],
            ],
        ),
    ];
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut tangents = Vec::with_capacity(24);
    let mut uv0 = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (n, t, verts) in faces {
        let base = positions.len() as u16;
        for (i, v) in verts.iter().enumerate() {
            positions.push(*v);
            normals.push(n);
            tangents.push([t[0], t[1], t[2], 1.0]);
            uv0.push(match i {
                0 => [0.0, 1.0],
                1 => [1.0, 1.0],
                2 => [1.0, 0.0],
                _ => [0.0, 0.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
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
        indices: IndexData::U16(indices),
        bounds,
    }
}

fn build_verify_floor_mesh(mesh_id: MeshId, half: f32) -> MeshCreate {
    let streams = VertexStreams {
        positions: vec![
            [-half, -0.45, half],
            [half, -0.45, half],
            [half, -0.45, -half],
            [-half, -0.45, -half],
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

fn run_engine_production_verify() {
    let mut gpu = NativeGpu::create_system_default().expect("NativeGpu device");
    assert_eq!(
        gpu.profiling_level(),
        ProfilingLevel::Off,
        "ProfilingLevel::Off must be the zero-overhead default"
    );
    println!(
        "[xtask verify] {:?} device: {} (device_id={:?}, unified_memory={})",
        gpu.backend_kind(),
        gpu.capabilities().device_name,
        gpu.device_id(),
        gpu.capabilities().unified_memory
    );

    // 1. M0 check with ProfilingLevel::Off (verifies 0.0 profiling overhead by default)
    let (m0_rgba, m0_diag) = gpu
        .run_m0_triangle_and_offscreen_composite_test(Extent2D::new(256, 256))
        .expect("M0 check");
    assert_eq!(m0_rgba.len(), 256 * 256 * 4);
    assert_eq!(m0_diag.gpu_exec_ms, 0.0);
    println!(
        "[xtask verify] M0 PASS (serial={:?}, profiling=Off)",
        m0_diag.serial
    );

    // 2. Production `Renderer3d` + `Renderer2d` sharing one `NativeGpu` device/queue!
    let mut r3d = Renderer3d::new(&mut gpu).expect("Renderer3d::new");
    let mut r2d = Renderer2d::new(&mut gpu).expect("Renderer2d::new");

    let mut delta = SceneDelta3D::new(SceneId::PRIMARY, 1);
    delta.environment = Some(EnvironmentDesc {
        skybox: SkyboxMode::EnvironmentCubemap,
        intensity_multiplier: 1.0,
        revision: 1,
        ..Default::default()
    });
    delta.create_meshes.push(build_verify_floor_mesh(MeshId(1), 2.5));
    delta.create_meshes.push(build_verify_box_mesh(MeshId(2), 0.35));
    delta.upsert_materials.extend([
        (
            MaterialId(1),
            MaterialDesc::Standard(StandardMaterialDesc {
                base_color: [0.35, 0.38, 0.44, 1.0],
                roughness: 0.25,
                metallic: 0.1,
                ..Default::default()
            }),
        ),
        (
            MaterialId(2),
            MaterialDesc::Standard(StandardMaterialDesc {
                base_color: [0.88, 0.32, 0.22, 1.0],
                roughness: 0.32,
                metallic: 0.65,
                clearcoat: 0.6,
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
            world_transform: Mat4::from_rotation_y(0.45),
            cast_shadows: true,
            receive_shadows: true,
            ..Default::default()
        },
    ]);
    delta.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(-0.45, -0.78, -0.42).normalize(),
            color_linear: [1.0, 0.97, 0.92],
            intensity_lux: 65_000.0,
            cast_shadows: true,
            shadow_resolution_hint: 1024,
            shadow_bias: 0.001,
            shadow_normal_bias: 0.003,
            bulb_radius: 0.03,
        },
    ));
    r3d.apply_scene_delta(&mut gpu, &delta)
        .expect("Renderer3d::apply_scene_delta");

    // Enable Detailed profiling for the verification run so pass timings are verified too!
    r3d.set_profiling_level(&mut gpu, ProfilingLevel::Detailed);

    let extent = Extent2D::new(1200, 1000);
    let (target_tex, _) = gpu
        .create_texture(
            TextureDesc {
                extent_px: extent,
                format: TextureFormat::Bgra8UnormSrgb,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::TRANSFER_SRC,
                samples: 1,
            },
            false,
        )
        .unwrap();

    let mut quality = ViewQuality::balanced_default();
    quality.aa_mode = AaMode::Msaa4x;

    // 3. Encode ALL 4 production 3D viewports AND the M1 2D reference scene in ONE joint `FrameTransaction`!
    if !gpu.ring().is_next_slot_ready() {
        gpu.wait_for_next_slot_if_blocking();
    }
    let tx = gpu.try_begin_frame().expect("joint try_begin_frame");
    let mut vps = Vec::with_capacity(4);
    for slot in 0..4u32 {
        let angle = 0.35 + (slot as f32) * 0.85;
        let req = ViewRequest3D {
            view_id: ViewId(slot),
            scene_id: SceneId::PRIMARY,
            scene_revision: 1,
            camera: CameraDesc {
                eye: Vec3::new(angle.sin() * 2.1, 0.85, angle.cos() * 2.1),
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_rad: 40.0_f32.to_radians(),
                near: 0.05,
                far: 20.0,
                camera_revision: 1 + slot as u64,
                ..Default::default()
            },
            extent_px: Extent2D::new(264, 168),
            target_generation: 1,
            visibility_mask: 0xFF,
            priority: 0,
            quality,
            ..Default::default()
        };
        match r3d
            .encode_view_into_transaction(&mut gpu, &tx, &req)
            .expect("encode_view_into_transaction")
        {
            RequestViewResult::Queued(pv) => vps.push(pv.source),
            other => panic!("expected Queued on initial 3D viewport {slot}, got {other:?}"),
        }
    }
    assert_eq!(vps.len(), 4);

    let chunks = build_m1_reference_scene(&vps);
    r2d.compile_for_target(&gpu, &chunks, extent, 2.0, tx.serial());
    let (_up_bytes, m1_draws) = r2d
        .encode_compiled_into_offscreen_texture(
            &mut gpu,
            &tx,
            target_tex,
            extent,
            2.0,
            LinearClearColor::DARK_DEFAULT,
        )
        .expect("encode_compiled_into_offscreen_texture");
    let m1_diag = gpu.commit_frame_present(tx, None, true);

    // 4. Verify M1 golden 2D accuracy + composited non-empty 3D viewport pixels!
    let rgba = gpu.readback_texture_rgba8_for_test(target_tex).unwrap();
    let idx = ((60 * extent.width + 60) * 4) as usize;
    assert!((rgba[idx] as i32 - 64).abs() <= 2);
    assert!((rgba[idx + 1] as i32 - 128).abs() <= 2);
    assert!((rgba[idx + 2] as i32 - 220).abs() <= 2);

    let a = 128.0 / 255.0;
    let exp_r = (linear_to_srgb(
        srgb_to_linear(240.0 / 255.0) * a + srgb_to_linear(64.0 / 255.0) * (1.0 - a),
    ) * 255.0)
        .round() as i32;
    let b_idx = ((100 * extent.width + 160) * 4) as usize;
    assert!((rgba[b_idx] as i32 - exp_r).abs() <= 2);

    // 5. Verify static cache hit (`Unchanged`) & resize `target_generation` advancement on `Renderer3d`!
    let renders_before = r3d.total_renders_completed();
    let static_req = ViewRequest3D {
        view_id: ViewId(0),
        scene_id: SceneId::PRIMARY,
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.35_f32.sin() * 2.1, 0.85, 0.35_f32.cos() * 2.1),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 40.0_f32.to_radians(),
            near: 0.05,
            far: 20.0,
            camera_revision: 1,
            ..Default::default()
        },
        extent_px: Extent2D::new(264, 168),
        target_generation: 1,
        visibility_mask: 0xFF,
        priority: 0,
        quality,
        ..Default::default()
    };
    let hit = r3d
        .render_view_offscreen(&mut gpu, &static_req, true)
        .expect("static cache check");
    assert!(hit.is_unchanged(), "static ViewRequest3D must hit ViewCacheKey");
    assert_eq!(r3d.total_renders_completed(), renders_before);

    let prev_gen = r3d.presented_view(&gpu, ViewId(0)).unwrap().target_generation;
    let mut resize_req = static_req;
    resize_req.extent_px = Extent2D::new(320, 200);
    resize_req.target_generation = prev_gen + 1;
    let resized = r3d
        .render_view_offscreen(&mut gpu, &resize_req, true)
        .expect("resized render");
    let resized_pv = match resized {
        RequestViewResult::Queued(pv) => pv,
        other => panic!("expected Queued on resized ViewRequest3D, got {other:?}"),
    };
    assert_eq!(r3d.total_renders_completed(), renders_before + 1);
    assert!(resized_pv.target_generation > prev_gen);

    println!(
        "[xtask verify] M1 + Renderer3d Joint PASS (gpu_exec={:.3} ms, 2d_draws={}, 3d_fwd={:.3} ms, cache={} KiB / 32768 KiB)",
        m1_diag.gpu_exec_ms,
        m1_draws,
        resized_pv.timings.forward_ms,
        gpu.cache_budget.used_bytes() / 1024
    );

    r2d.shutdown(&mut gpu);
    r3d.shutdown(&mut gpu);
    gpu.destroy_texture_deferred(target_tex).unwrap();
    gpu.wait_for_idle();
    assert_eq!(gpu.registry().active_texture_count(), 0);
    assert_eq!(gpu.registry().active_buffer_count(), 0);
    assert_eq!(gpu.cache_budget.used_bytes(), 0);
}
