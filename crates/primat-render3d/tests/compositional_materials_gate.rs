//! Cross-Backend 9-Class Compositional & Specialized Material System Gate (`Track 2B`).
//!
//! Exercises all 9 `MaterialDesc` classes (`Standard`, `LayeredSurface`, `DielectricShell` with
//! `AreaCatchlightDesc` & mucosal zone, `WetSurface`, `Fiber`, `Unlit`, `ComposableTissue` with
//! Beer-Lambert chromophores + `TubularReliefNetworkDesc` + `Scar` + `Landmarks` + vertex
//! displacement, `RefractiveChamber` Snell refraction + bilateral iris, and `MineralizedWetSurface`
//! enamel/dentine + mucosa + papillae) across shadows, depth-velocity prepass, skin mask, GTAO,
//! SSR, Separable SSS, TAA, Bloom, DoF, and Post-Tonemap on `NativeGpu` (Metal 3.1 & Vulkan 1.4).

use std::f32::consts::{PI, TAU};

use glam::{Mat4, Vec3};
use primat_gpu::{Extent2D, NativeGpu};
use primat_render3d::{MaterialTable, Renderer3d};
use primat_view3d::{
    AaMode, AoQualityMode, AreaCatchlightDesc, CameraDesc, ComposableTissueMaterialDesc,
    DebugViewMode, DielectricShellMaterialDesc, EnvironmentDesc, EnvironmentId, FiberAttributes,
    FiberMaterialDesc, IndexData, LayeredSurfaceMaterialDesc, LightDesc3D, LightId,
    LocalizedTissueSpotDesc, MaterialAlphaMode, MaterialDesc, MaterialId, MeshCreate, MeshId,
    MineralizedWetSurfaceMaterialDesc, OpticalIrisZoneDesc, PartDesc, PartId,
    RefractiveChamberMaterialDesc, RequestViewResult, SceneDelta3D, SceneId, ShadowQualityMode,
    SkyboxMode, StandardMaterialDesc, SurfaceAttributes, TissueRegionHighlightDesc,
    TubularSegmentDesc, TubularSegmentKind, UnlitMaterialDesc, VertexStreams, ViewId, ViewQuality,
    ViewRequest3D, WetSurfaceMaterialDesc,
};

fn build_rich_sphere(
    mesh_id: MeshId,
    radius: f32,
    segs_u: u32,
    segs_v: u32,
    vertex_color_fn: impl Fn(f32, f32, Vec3) -> [f32; 4],
    region_uv_fn: impl Fn(f32, f32, Vec3) -> [f32; 2],
) -> MeshCreate {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut tangents = Vec::new();
    let mut uv0 = Vec::new();
    let mut color0 = Vec::new();
    let mut region_uv = Vec::new();
    let mut layer_masks = Vec::new();
    let mut strain = Vec::new();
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
            let p = n * radius;
            positions.push(p.to_array());
            normals.push(n.to_array());
            tangents.push([t.x, t.y, t.z, 1.0]);
            uv0.push([u, v]);
            let vc = vertex_color_fn(u, v, n);
            color0.push(vc);
            region_uv.push(region_uv_fn(u, v, n));
            layer_masks.push(vc);
            strain.push((n.x * 0.2).clamp(-0.5, 0.5));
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

    let reference_pos = positions.clone();
    let streams = VertexStreams {
        positions,
        normals,
        tangents,
        uv0,
        color0,
        surface_attrs: Some(SurfaceAttributes {
            reference_pos,
            strain,
            has_reference_pos: true,
            layer_masks,
            region_uv,
        }),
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

fn build_fiber_bundle(mesh_id: MeshId) -> MeshCreate {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut tangent_width = Vec::new();
    let mut across_along_uv = Vec::new();
    let mut canopy_ao_tier_seed = Vec::new();
    let mut pigment_rgba = Vec::new();
    let mut indices = Vec::new();

    for s in 0..24u32 {
        let frac = s as f32 / 24.0;
        let x0 = (frac - 0.5) * 0.16;
        let z0 = ((s % 5) as f32 - 2.0) * 0.015;
        let base_v = positions.len() as u32;
        for seg in 0..=6u32 {
            let v = seg as f32 / 6.0;
            let y = 0.14 - v * 0.28;
            let curve_z = z0 + (v * PI).sin() * 0.03;
            for side in [-1.0_f32, 1.0_f32] {
                positions.push([x0, y, curve_z]);
                normals.push([0.0, 0.25, 0.968]);
                tangent_width.push([0.0, -0.98, 0.20, side * 0.00045]);
                across_along_uv.push([if side < 0.0 { 0.0 } else { 1.0 }, v]);
                canopy_ao_tier_seed
                    .push([0.75, 10.0 + ((s as f32 * 0.618034).fract()) * 0.95]);
                pigment_rgba.push([0.42, 0.24, 0.12, (s as f32 * 0.17).fract()]);
            }
        }
        for seg in 0..6u32 {
            let r0 = base_v + seg * 2;
            let r1 = r0 + 2;
            indices.extend_from_slice(&[r0, r0 + 1, r1, r0 + 1, r1 + 1, r1]);
        }
    }

    let streams = VertexStreams {
        positions,
        normals,
        fiber_attrs: Some(FiberAttributes {
            tangent_width,
            across_along_uv,
            canopy_ao_tier_seed,
            pigment_rgba,
        }),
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

fn mean_luma_rect(rgba: &[u8], w: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> f64 {
    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * w + x) * 4) as usize;
            sum += 0.2126 * rgba[idx] as f64
                + 0.7152 * rgba[idx + 1] as f64
                + 0.0722 * rgba[idx + 2] as f64;
            cnt += 1;
        }
    }
    sum / (cnt.max(1) as f64)
}

#[test]
fn compositional_table_specialization_bits_and_precomputations() {
    let mut table = MaterialTable::new();

    // 1. ComposableTissue with active vascular + tendon relief, scar, landmarks, clearcoat, SSS
    let mut tissue = ComposableTissueMaterialDesc::default();
    tissue.tubular_network.trunk_visibility = 0.85;
    tissue.tubular_network.relief_extrusion_m = 0.0018;
    tissue.tubular_network.tendon_definition = 0.75;
    tissue.tubular_network.segment_count = 2;
    tissue.tubular_network.segments[0] = TubularSegmentDesc {
        kind: TubularSegmentKind::CylindricalVein,
        p0: [-0.08, -0.05, 0.10],
        p1: [0.08, 0.07, 0.12],
        dir0: [0.0, 0.0, 1.0],
        dir1: [0.0, 1.0, 0.0],
        radii_weights: [0.004, 0.008, 1.0, 0.8],
        axial_bounds: [-1.0, 1.0, 0.02, 0.0],
    };
    tissue.tubular_network.segments[1] = TubularSegmentDesc {
        kind: TubularSegmentKind::LinearTendon,
        p0: [0.0, -0.10, 0.12],
        p1: [0.0, 0.10, 0.12],
        dir0: [0.0, 0.0, 1.0],
        dir1: [0.0, 1.0, 0.0],
        radii_weights: [0.005, 0.010, 0.9, 1.0],
        axial_bounds: [-1.0, 1.0, 0.02, 0.0],
    };
    tissue.surface.scar_intensity = 0.75;
    tissue.surface.scar_start = [-0.06, 0.02, 0.14];
    tissue.surface.scar_end = [0.06, -0.03, 0.14];
    tissue.surface.radial_landmark_enabled = true;
    tissue.surface.radial_landmark_sym_pos = [0.05, 0.02, 0.14];
    tissue.surface.radial_landmark_pigment = 0.6;
    tissue.surface.sebum_coat = 0.55;
    tissue.surface.pore_relief = 0.65;
    tissue.chromophores.sss_strength = 0.85;

    table.upsert(MaterialId(10), MaterialDesc::ComposableTissue(tissue));

    // 2. DielectricShell with AreaCatchlightDesc
    let dome_shell = DielectricShellMaterialDesc {
        meniscus_mode: false,
        catchlights: AreaCatchlightDesc {
            enabled: true,
            intensity: 1.35,
            ..Default::default()
        },
        ..Default::default()
    };
    table.upsert(MaterialId(11), MaterialDesc::DielectricShell(dome_shell));

    // 3. DielectricShell meniscus with mucosal zone
    let meniscus_shell = DielectricShellMaterialDesc {
        meniscus_mode: true,
        mucosal_zone_enabled: true,
        ..Default::default()
    };
    table.upsert(MaterialId(12), MaterialDesc::DielectricShell(meniscus_shell));

    table.rebuild_if_dirty();

    let s_tissue = table.slot(MaterialId(10));
    assert!(s_tissue.spec_flags.has_vertex_displacement);
    assert!(s_tissue.spec_flags.has_tubular_relief);
    assert!(s_tissue.spec_flags.has_micro_relief);
    assert!(s_tissue.spec_flags.has_scar);
    assert!(s_tissue.spec_flags.has_landmarks);
    assert!(s_tissue.spec_flags.has_clearcoat);
    assert!(s_tissue.spec_flags.has_subsurface);
    assert_eq!(table.tissue[s_tissue.index as usize].tubular_meta[1], 2.0);
    assert!(table.tissue[s_tissue.index as usize].scar_ab_inv_len_sq[3] > 1.0);

    let s_dome = table.slot(MaterialId(11));
    assert!(s_dome.spec_flags.has_area_catchlights);
    assert!(!s_dome.spec_flags.has_mucosal_zone);

    let s_men = table.slot(MaterialId(12));
    assert!(!s_men.spec_flags.has_area_catchlights);
    assert!(s_men.spec_flags.has_mucosal_zone);
}

#[test]
fn compositional_all_9_material_classes_render_full_pipeline_on_gpu() {
    let mut gpu = NativeGpu::create_system_default().expect("GPU device");
    let mut renderer = Renderer3d::new(&mut gpu).expect("Renderer3d::new");

    let scene_id = SceneId(2026);
    let mut delta = SceneDelta3D::new(scene_id, 1);
    delta.environment = Some(EnvironmentDesc {
        env_id: EnvironmentId::DEFAULT,
        skybox: SkyboxMode::SolidColor([0.01, 0.01, 0.015, 1.0]),
        intensity_multiplier: 1.15,
        rotation_yaw_rad: 0.0,
        sh_irradiance_override: None,
        revision: 1,
    });

    // Shared sphere mesh with rich SurfaceAttributes:
    // - standard / layered / wet / tissue sphere
    let sphere_main = build_rich_sphere(
        MeshId(1),
        0.16,
        36,
        24,
        |_u, v, n| [0.75, (1.0 - v).clamp(0.0, 1.0), (n.z * 0.5 + 0.5), 0.70],
        |u, v, _n| [u, v],
    );
    // - refractive chamber eyeball sphere (+Z pole = iris/cornea dome at uv (0.5, 0.5))
    let sphere_eye = build_rich_sphere(
        MeshId(2),
        0.16,
        36,
        24,
        |_u, _v, n| {
            let front = n.z.clamp(0.0, 1.0);
            [0.85, 0.15 * (1.0 - front), 0.10, 0.90]
        },
        |_u, _v, n| [0.5 + n.x * 0.38, 0.5 - n.y * 0.38],
    );
    // - mineralized wet surface sphere (top half enamel tooth `uv1.x=0`, bottom half mucosa/tongue `uv1.x=0.5..1.0`)
    let sphere_oral = build_rich_sphere(
        MeshId(3),
        0.16,
        36,
        24,
        |_u, v, _n| [0.92, (1.0 - v) * 0.35, 0.85, 0.90],
        |_u, _v, n| {
            if n.y >= 0.0 {
                [0.0, (1.0 - n.y).clamp(0.0, 1.0)]
            } else {
                [0.85, (-n.y).clamp(0.0, 1.0)]
            }
        },
    );
    let fiber_mesh = build_fiber_bundle(MeshId(4));
    delta
        .create_meshes
        .extend([sphere_main, sphere_eye, sphere_oral, fiber_mesh]);

    // Register all 9 material classes (`0..=8`)
    // Class 0: Standard (with clearcoat)
    delta.upsert_materials.push((
        MaterialId(1),
        MaterialDesc::Standard(StandardMaterialDesc {
            base_color: [0.85, 0.28, 0.22, 1.0],
            roughness: 0.28,
            metallic: 0.15,
            clearcoat: 0.65,
            clearcoat_roughness: 0.08,
            ..Default::default()
        }),
    ));
    // Class 1: LayeredSurface
    delta.upsert_materials.push((
        MaterialId(2),
        MaterialDesc::LayeredSurface(LayeredSurfaceMaterialDesc {
            base_color: [0.76, 0.56, 0.46],
            roughness: 0.42,
            subsurface_strength: 0.85,
            coat_weight: 0.35,
            micro_relief_strength: 0.65,
            ..Default::default()
        }),
    ));
    // Class 2a: DielectricShell dome with AreaCatchlightDesc (transparent overlay on eyeball)
    let shell_dome = DielectricShellMaterialDesc {
        meniscus_mode: false,
        tint_linear: [0.0, 0.0, 0.0], // Zero tint (cornea preset): Fresnel/IBL + catchlight preserved!
        catchlights: AreaCatchlightDesc {
            enabled: true,
            intensity: 1.5,
            key_light_dir: [0.35, 0.48, 0.80],
            ..Default::default()
        },
        ..Default::default()
    };
    delta
        .upsert_materials
        .push((MaterialId(3), MaterialDesc::DielectricShell(shell_dome)));

    // Class 2b: DielectricShell meniscus with mucosal zone
    let shell_meniscus = DielectricShellMaterialDesc {
        meniscus_mode: true,
        mucosal_zone_enabled: true,
        ..Default::default()
    };
    delta.upsert_materials.push((
        MaterialId(30),
        MaterialDesc::DielectricShell(shell_meniscus),
    ));

    // Class 3: WetSurface
    delta.upsert_materials.push((
        MaterialId(4),
        MaterialDesc::WetSurface(WetSurfaceMaterialDesc {
            base_color: [0.68, 0.26, 0.30],
            wetness: 0.90,
            micro_relief_strength: 0.7,
            subsurface_strength: 0.6,
            ..Default::default()
        }),
    ));
    // Class 4: Fiber
    delta.upsert_materials.push((
        MaterialId(5),
        MaterialDesc::Fiber(FiberMaterialDesc::default()),
    ));
    // Class 5: Unlit
    delta.upsert_materials.push((
        MaterialId(6),
        MaterialDesc::Unlit(UnlitMaterialDesc {
            color_linear: [0.22, 0.82, 0.52, 1.0],
            alpha_mode: MaterialAlphaMode::Opaque,
            ..Default::default()
        }),
    ));
    // Class 6: ComposableTissue (with vertex displacement + veins + scar + landmarks + macules)
    let mut tissue = ComposableTissueMaterialDesc::default();
    tissue.chromophores.pigment_concentration = 0.32;
    tissue.chromophores.perfusion_density = 0.55;
    tissue.chromophores.solar_macules = 0.45;
    tissue.chromophores.cellular_spots = 0.35;
    tissue.chromophores.sss_strength = 0.92;
    tissue.tubular_network.trunk_visibility = 0.90;
    tissue.tubular_network.relief_extrusion_m = 0.0022;
    tissue.tubular_network.tendon_definition = 0.80;
    tissue.tubular_network.segment_count = 2;
    tissue.tubular_network.segments[0] = TubularSegmentDesc {
        kind: TubularSegmentKind::CylindricalVein,
        p0: [-0.10, -0.06, 0.12],
        p1: [0.10, 0.08, 0.14],
        dir0: [0.0, 0.0, 1.0],
        dir1: [0.0, 1.0, 0.0],
        radii_weights: [0.006, 0.012, 1.0, 0.9],
        axial_bounds: [-1.0, 1.0, 0.02, 0.0],
    };
    tissue.tubular_network.segments[1] = TubularSegmentDesc {
        kind: TubularSegmentKind::LinearTendon,
        p0: [0.0, -0.12, 0.13],
        p1: [0.0, 0.12, 0.13],
        dir0: [0.0, 0.0, 1.0],
        dir1: [0.0, 1.0, 0.0],
        radii_weights: [0.008, 0.016, 1.0, 1.0],
        axial_bounds: [-1.0, 1.0, 0.02, 0.0],
    };
    tissue.surface.sebum_coat = 0.65;
    tissue.surface.pore_relief = 0.75;
    tissue.surface.scar_intensity = 0.80;
    tissue.surface.scar_start = [-0.08, 0.03, 0.15];
    tissue.surface.scar_end = [0.08, -0.02, 0.15];
    tissue.surface.radial_landmark_enabled = true;
    tissue.surface.radial_landmark_sym_pos = [0.05, 0.04, 0.15];
    tissue.surface.radial_landmark_pigment = 0.55;
    tissue.surface.radial_landmark_radius_m = 0.035;
    delta
        .upsert_materials
        .push((MaterialId(7), MaterialDesc::ComposableTissue(tissue)));

    // Class 7: RefractiveChamber (Snell anterior chamber + bilateral iris zones + sclera vasculature)
    let mut chamber = RefractiveChamberMaterialDesc::default();
    chamber.primary_zone = OpticalIrisZoneDesc {
        stromal_tint_rgb: [0.22, 0.54, 0.80],
        pigment_concentration: 0.24,
        limbal_ring: 0.72,
        substrate_vascularity: 0.35,
        trabeculae_detail: 0.65,
        aperture_dilation: 0.38,
        iris_scale: 1.0,
        ..Default::default()
    };
    chamber.secondary_zone = chamber.primary_zone;
    delta
        .upsert_materials
        .push((MaterialId(8), MaterialDesc::RefractiveChamber(chamber)));

    // Class 8: MineralizedWetSurface (enamel/dentine + gingiva + tongue papillae)
    let mineralized = MineralizedWetSurfaceMaterialDesc::default();
    delta.upsert_materials.push((
        MaterialId(9),
        MaterialDesc::MineralizedWetSurface(mineralized),
    ));

    // Arrange a 3x3 grid of all 9 material classes in front of an orthographic camera!
    // Row 0 (top, y = +0.42):    [0] Standard (-0.45), [1] LayeredSurface (0.0), [2] WetSurface (+0.45)
    // Row 1 (middle, y = 0.0):   [3] Fiber (-0.45),    [4] Unlit (0.0),          [5] ComposableTissue (+0.45)
    // Row 2 (bottom, y = -0.42): [6] RefractiveChamber + DielectricShell Dome (-0.45),
    //                            [7] MineralizedWetSurface (0.0),
    //                            [8] DielectricShell Meniscus over Tissue (+0.45)
    let grid: [(u64, MeshId, MaterialId, [f32; 3]); 9] = [
        (1, MeshId(1), MaterialId(1), [-0.45, 0.42, 0.0]),
        (2, MeshId(1), MaterialId(2), [0.0, 0.42, 0.0]),
        (3, MeshId(1), MaterialId(4), [0.45, 0.42, 0.0]),
        (4, MeshId(4), MaterialId(5), [-0.45, 0.0, 0.0]),
        (5, MeshId(1), MaterialId(6), [0.0, 0.0, 0.0]),
        (6, MeshId(1), MaterialId(7), [0.45, 0.0, 0.0]),
        (7, MeshId(2), MaterialId(8), [-0.45, -0.42, 0.0]),
        (8, MeshId(3), MaterialId(9), [0.0, -0.42, 0.0]),
        (9, MeshId(1), MaterialId(7), [0.45, -0.42, 0.0]),
    ];
    for (pid, mid, mat_id, pos) in grid {
        delta.upsert_parts.push(PartDesc {
            part_id: PartId(pid),
            mesh_id: mid,
            material_id: mat_id,
            world_transform: Mat4::from_translation(Vec3::from_array(pos)),
            cast_shadows: true,
            receive_shadows: true,
            ..Default::default()
        });
    }
    // Transparent corneal dome shell over the RefractiveChamber eyeball (cell 6)
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(10),
        mesh_id: MeshId(2),
        material_id: MaterialId(3),
        world_transform: Mat4::from_translation(Vec3::new(-0.45, -0.42, 0.004))
            * Mat4::from_scale(Vec3::splat(1.015)),
        cast_shadows: false,
        receive_shadows: false,
        sort_bias: 1,
        ..Default::default()
    });
    // Transparent tear meniscus + mucosal shell over cell 8
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(11),
        mesh_id: MeshId(2),
        material_id: MaterialId(30),
        world_transform: Mat4::from_translation(Vec3::new(0.45, -0.42, 0.004))
            * Mat4::from_scale(Vec3::splat(1.015)),
        cast_shadows: false,
        receive_shadows: false,
        sort_bias: 2,
        ..Default::default()
    });

    delta.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(-0.35, -0.48, -0.80).normalize(),
            color_linear: [1.0, 0.98, 0.95],
            intensity_lux: 55_000.0,
            cast_shadows: true,
            shadow_bias: 0.001,
            shadow_normal_bias: 0.01,
            shadow_resolution_hint: 1024,
            bulb_radius: 0.03,
        },
    ));

    renderer
        .apply_scene_delta(&mut gpu, &delta)
        .expect("apply_scene_delta");

    // Full production pipeline: Shadows + Prepass + SkinMask + Hi-Z + GTAO + Contact Shadows +
    // SSR + Separable SSS + Split Transparent + TAA + Bloom + DoF + Post-Tonemap!
    let mut quality = ViewQuality::ultra_default();
    quality.aa_mode = AaMode::TaaUltra;
    quality.shadow_mode = ShadowQualityMode::PcssSoft;
    quality.ao_mode = AoQualityMode::GtaoHalfBalanced;
    quality.contact_shadows_enabled = true;
    quality.ssr_enabled = true;
    quality.sss_screen_space_enabled = true;
    quality.bloom_enabled = true;
    quality.dof_enabled = true;
    quality.dof_focus_distance = 2.0;
    quality.dof_coc_scale = 0.35;

    let ext = Extent2D::new(300, 300);
    let req = ViewRequest3D {
        view_id: ViewId(1),
        scene_id,
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.0, 0.0, 2.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 36.0_f32.to_radians(),
            ortho_half_height: Some(0.68),
            near: 0.1,
            far: 10.0,
            camera_revision: 1,
        },
        extent_px: ext,
        quality,
        clear_color: [0.005, 0.005, 0.008, 1.0],
        ..Default::default()
    };

    let res = renderer
        .render_view_offscreen(&mut gpu, &req, true)
        .expect("render 9-class compositional scene");
    assert!(matches!(res, RequestViewResult::Queued(_)));

    // Also render frame 2 to exercise TAA history reprojection + depth/normal copy!
    let res2 = renderer
        .render_view_offscreen(&mut gpu, &req, true)
        .expect("render TAA accumulate step #2");
    assert!(matches!(res2, RequestViewResult::Queued(_)));

    let sdr = renderer.view_sdr_texture(ViewId(1)).unwrap();
    let rgba = gpu.readback_texture_rgba8_for_test(sdr).unwrap();

    // Verify every single cell in the 3x3 grid rendered bright, shaded pixels well above background!
    let cell_centers_px: [(&str, u32, u32); 9] = [
        ("Standard", 50, 54),
        ("LayeredSurface", 150, 54),
        ("WetSurface", 250, 54),
        ("Fiber", 50, 150),
        ("Unlit", 150, 150),
        ("ComposableTissue", 250, 150),
        ("RefractiveChamber+ShellDome", 50, 246),
        ("MineralizedWetSurface", 150, 246),
        ("ComposableTissue+MeniscusShell", 250, 246),
    ];

    for (label, cx, cy) in cell_centers_px {
        let luma = mean_luma_rect(&rgba, ext.width, cx - 10, cy - 10, cx + 10, cy + 10);
        assert!(
            luma > 25.0,
            "9-class cell `{label}` at ({cx},{cy}) must be brightly shaded (got mean luma {luma:.2})"
        );
    }

    // Verify DielectricShell AreaCatchlight adds measurable specular energy over bare RefractiveChamber!
    let mut no_shell_delta = SceneDelta3D::new(scene_id, 2);
    no_shell_delta.remove_parts.push(PartId(10));
    renderer
        .apply_scene_delta(&mut gpu, &no_shell_delta)
        .unwrap();
    let mut req_no_shell = req.clone();
    req_no_shell.scene_revision = 2;
    req_no_shell.reset_history = true;
    renderer
        .render_view_offscreen(&mut gpu, &req_no_shell, true)
        .unwrap();
    let rgba_no_shell = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(1)).unwrap())
        .unwrap();
    let luma_with_shell = mean_luma_rect(&rgba, ext.width, 36, 232, 64, 260);
    let luma_bare_chamber = mean_luma_rect(&rgba_no_shell, ext.width, 36, 232, 64, 260);
    assert!(
        (luma_with_shell - luma_bare_chamber).abs() > 0.8,
        "DielectricShell dome + AreaCatchlight must measurably contribute over bare RefractiveChamber ({luma_with_shell:.2} vs {luma_bare_chamber:.2})"
    );

    renderer.shutdown(&mut gpu);
}

#[test]
fn diagnostic_view_modes_and_localized_tissue_spots_on_gpu() {
    let mut gpu = NativeGpu::create_system_default().expect("GPU device");
    let mut renderer = Renderer3d::new(&mut gpu).expect("Renderer3d::new");

    let scene_id = SceneId(2027);
    let mut delta = SceneDelta3D::new(scene_id, 1);
    delta.environment = Some(EnvironmentDesc {
        env_id: EnvironmentId::DEFAULT,
        skybox: SkyboxMode::SolidColor([0.015, 0.018, 0.024, 1.0]),
        intensity_multiplier: 1.15,
        rotation_yaw_rad: 0.0,
        sh_irradiance_override: None,
        revision: 1,
    });

    let sphere_tissue = build_rich_sphere(
        MeshId(1),
        0.22,
        36,
        24,
        |_u, _v, _n| [0.25, 0.0, 0.25, 0.45],
        |_u, _v, _n| [0.0, 0.0],
    );
    let sphere_inner = build_rich_sphere(
        MeshId(2),
        0.10,
        20,
        16,
        |_u, _v, _n| [0.85, 0.0, 0.5, 0.2],
        |_u, _v, _n| [0.8, 0.0],
    );
    delta.create_meshes.push(sphere_tissue);
    delta.create_meshes.push(sphere_inner);
    delta.create_meshes.push(build_fiber_bundle(MeshId(3)));

    let base_tissue = ComposableTissueMaterialDesc::default();
    delta
        .upsert_materials
        .push((MaterialId(1), MaterialDesc::ComposableTissue(base_tissue)));
    delta.upsert_materials.push((
        MaterialId(2),
        MaterialDesc::MineralizedWetSurface(MineralizedWetSurfaceMaterialDesc::default()),
    ));
    delta.upsert_materials.push((
        MaterialId(3),
        MaterialDesc::Fiber(FiberMaterialDesc::default()),
    ));

    delta.upsert_parts.push(PartDesc {
        part_id: PartId(1),
        mesh_id: MeshId(1),
        material_id: MaterialId(1),
        world_transform: Mat4::IDENTITY,
        ..Default::default()
    });
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(2),
        mesh_id: MeshId(2),
        material_id: MaterialId(2),
        world_transform: Mat4::from_translation(Vec3::new(0.0, 0.0, -0.02)),
        ..Default::default()
    });
    delta.upsert_parts.push(PartDesc {
        part_id: PartId(3),
        mesh_id: MeshId(3),
        material_id: MaterialId(3),
        world_transform: Mat4::from_translation(Vec3::new(0.0, 0.16, 0.06)),
        ..Default::default()
    });

    delta.upsert_lights.push((
        LightId(1),
        LightDesc3D::Directional {
            direction: Vec3::new(-0.45, -0.55, -0.70).normalize(),
            color_linear: [1.0, 0.98, 0.95],
            intensity_lux: 18_000.0,
            cast_shadows: true,
            shadow_bias: 0.001,
            shadow_normal_bias: 0.01,
            shadow_resolution_hint: 1024,
            bulb_radius: 0.03,
        },
    ));
    renderer.apply_scene_delta(&mut gpu, &delta).unwrap();

    let ext = Extent2D::new(192, 192);
    let mut base_req = ViewRequest3D {
        view_id: ViewId(1),
        scene_id,
        scene_revision: 1,
        camera: CameraDesc {
            eye: Vec3::new(0.0, 0.0, 0.85),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 36.0_f32.to_radians(),
            ortho_half_height: None,
            near: 0.05,
            far: 10.0,
            camera_revision: 1,
        },
        extent_px: ext,
        quality: ViewQuality {
            aa_mode: AaMode::SpatialEdge1x,
            ao_mode: AoQualityMode::GtaoHalfBalanced,
            shadow_mode: ShadowQualityMode::Pcf3x3,
            ..ViewQuality::balanced_default()
        },
        ..Default::default()
    };

    // 1. Verify all 6 viewport diagnostic shading modes render cleanly & distinctly.
    let modes = [
        ("Final", DebugViewMode::Final),
        ("Wireframe", DebugViewMode::Wireframe),
        ("PointCloud", DebugViewMode::PointCloud),
        ("Clay", DebugViewMode::Clay),
        ("XRay", DebugViewMode::XRay),
        ("WorldNormal", DebugViewMode::WorldNormal),
    ];
    let mut renders: Vec<(&str, Vec<u8>)> = Vec::with_capacity(modes.len());
    for (idx, (label, mode)) in modes.iter().enumerate() {
        let mut r = base_req.clone();
        r.view_id = ViewId((idx + 1) as u32);
        r.debug_mode = *mode;
        r.reset_history = true;
        let res = renderer.render_view_offscreen(&mut gpu, &r, true).unwrap();
        assert!(matches!(res, RequestViewResult::Queued(_)));
        let sdr = renderer.view_sdr_texture(r.view_id).unwrap();
        let rgba = gpu.readback_texture_rgba8_for_test(sdr).unwrap();
        let center_luma = mean_luma_rect(&rgba, ext.width, 64, 64, 128, 128);
        assert!(
            center_luma > 8.0,
            "diagnostic mode `{label}` produced blank center (luma={center_luma:.2})"
        );
        renders.push((*label, rgba));
    }
    // Every mode pair must produce distinct images.
    for i in 0..renders.len() {
        for j in (i + 1)..renders.len() {
            let diff: u64 = renders[i]
                .1
                .iter()
                .zip(renders[j].1.iter())
                .map(|(&a, &b)| a.abs_diff(b) as u64)
                .sum();
            let mean_diff = diff as f64 / renders[i].1.len() as f64;
            assert!(
                mean_diff > 1.5,
                "diagnostic modes `{}` and `{}` were unexpectedly identical (mean_diff={mean_diff:.3})",
                renders[i].0,
                renders[j].0
            );
        }
    }

    // 2. Verify localized tissue spot (raised dark mole) & 3D region highlight change center pixels.
    let base_final_rgba = &renders[0].1;
    let base_center_luma = mean_luma_rect(base_final_rgba, ext.width, 86, 86, 106, 106);

    let mut spot_tissue = base_tissue;
    spot_tissue.localized_spot_count = 1;
    spot_tissue.localized_spots[0] = LocalizedTissueSpotDesc {
        reference_pos: [0.0, 0.0, 0.22],
        radius_m: 0.045,
        surface_normal: [0.0, 0.0, 1.0],
        aspect_ratio: 1.1,
        pigment_density: 0.95,
        pigment_warmth: 0.35,
        elevation_m: 0.002,
        border_softness: 0.25,
        angle_rad: 0.2,
        irregularity: 0.15,
        selected_highlight: 0.0,
        shape_seed: 3.0,
    };
    let mut spot_delta = SceneDelta3D::new(scene_id, 2);
    spot_delta
        .upsert_materials
        .push((MaterialId(1), MaterialDesc::ComposableTissue(spot_tissue)));
    renderer.apply_scene_delta(&mut gpu, &spot_delta).unwrap();

    base_req.scene_revision = 2;
    base_req.debug_mode = DebugViewMode::Final;
    base_req.reset_history = true;
    renderer
        .render_view_offscreen(&mut gpu, &base_req, true)
        .unwrap();
    let spot_rgba = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(1)).unwrap())
        .unwrap();
    let spot_center_luma = mean_luma_rect(&spot_rgba, ext.width, 86, 86, 106, 106);
    assert!(
        spot_center_luma < base_center_luma - 12.0,
        "localized pigmented mole must visibly darken center skin ({spot_center_luma:.2} vs base {base_center_luma:.2})"
    );

    let mut hl_tissue = base_tissue;
    hl_tissue.region_highlight = TissueRegionHighlightDesc {
        center_ref: [0.0, 0.0, 0.22],
        half_extents_m: [0.08, 0.08, 0.08],
        color_rgb: [0.20, 0.78, 1.0],
        alpha: 0.85,
        bilateral_mirror_x: false,
    };
    let mut hl_delta = SceneDelta3D::new(scene_id, 3);
    hl_delta
        .upsert_materials
        .push((MaterialId(1), MaterialDesc::ComposableTissue(hl_tissue)));
    renderer.apply_scene_delta(&mut gpu, &hl_delta).unwrap();

    base_req.scene_revision = 3;
    base_req.reset_history = true;
    renderer
        .render_view_offscreen(&mut gpu, &base_req, true)
        .unwrap();
    let hl_rgba = gpu
        .readback_texture_rgba8_for_test(renderer.view_sdr_texture(ViewId(1)).unwrap())
        .unwrap();
    let mut center_diff = 0u64;
    let mut center_bytes = 0u64;
    for y in 76..116 {
        for x in 76..116 {
            let idx = ((y * ext.width + x) * 4) as usize;
            for c in 0..3 {
                center_diff += base_final_rgba[idx + c].abs_diff(hl_rgba[idx + c]) as u64;
                center_bytes += 1;
            }
        }
    }
    let mean_center_diff = center_diff as f64 / center_bytes.max(1) as f64;
    assert!(
        mean_center_diff > 6.0,
        "3D tissue region highlight must visibly tint the hovered/selected anatomical region (mean_center_diff={mean_center_diff:.2})"
    );

    renderer.shutdown(&mut gpu);
}
