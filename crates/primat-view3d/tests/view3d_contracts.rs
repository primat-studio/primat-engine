//! Integration & contract tests for `primat-view3d`.

use glam::{Mat4, Quat, Vec3};
use primat_gpu::{Extent2D, SampleLeaseId, TextureViewId};
use primat_view3d::*;

#[test]
fn slot_ring_enforces_three_slot_lifecycle_resize_and_failure_safety() {
    let mut ring = ViewportSlotRing::new(ViewId(0), 3);
    let g1 = ring.resize(Extent2D::new(640, 480));

    // 1. Producer writes slot 0 -> Ready -> Consumer reads slot 0
    let (s0, gen0) = ring.acquire_for_producer(10).unwrap();
    assert_eq!(gen0, g1);
    assert!(ring.mark_producer_ready(s0, 10, gen0));
    assert!(ring.begin_consumer_read(s0, SampleLeaseId(1)));

    // 2. Resize while slot 0 is actively read -> slot 0 stays displayed until new gen finishes
    let g2 = ring.resize(Extent2D::new(1280, 720));
    assert_ne!(g1, g2);
    assert_eq!(ring.displayed_slot, Some(s0));

    // 3. Producer fails submit on slot 1 -> safely returns to Idle
    let (s1, _gen1) = ring.acquire_for_producer(11).unwrap();
    assert_ne!(s1, s0);
    ring.mark_producer_failed(s1);
    assert_eq!(ring.failed_submits, 1);
    assert_eq!(ring.slots[s1], SlotState::Idle);

    // 4. Producer writes slot 1 for generation g2 -> Ready becomes new displayed slot
    let (s1b, gen1b) = ring.acquire_for_producer(12).unwrap();
    assert_eq!(gen1b, g2);
    assert!(ring.mark_producer_ready(s1b, 12, gen1b));
    assert_eq!(ring.displayed_slot, Some(s1b));

    // 5. Delayed consumer finishes reading old slot 0 -> retires cleanly
    ring.finish_consumer_read(s0);
    assert!(matches!(
        ring.slots[s0],
        SlotState::Retired { target_generation } if target_generation == g1
    ));

    // 6. Stale producer completion from old generation is rejected & retired
    let (s2, _) = ring.acquire_for_producer(13).unwrap();
    assert!(!ring.mark_producer_ready(s2, 13, g1));
}

#[test]
fn aabb3_from_positions_union_extents_and_affine_transform() {
    assert!(!Aabb3::EMPTY.is_valid());
    assert!(!Aabb3::from_positions(&[]).is_valid());
    assert!(!Aabb3::from_positions(&[[f32::NAN, 0.0, 0.0]]).is_valid());

    let a = Aabb3::from_positions(&[[-1.0, 0.0, 2.0], [3.0, 4.0, 6.0]]);
    assert!(a.is_valid());
    assert_eq!(a.center(), Vec3::new(1.0, 2.0, 4.0));
    assert_eq!(a.extents(), Vec3::new(4.0, 4.0, 4.0));
    assert_eq!(a.half_extents(), Vec3::new(2.0, 2.0, 2.0));

    let b = Aabb3::from_positions(&[[2.0, -2.0, 0.0], [5.0, 1.0, 3.0]]);
    assert!(a.intersects(b));
    let u = a.union(b);
    assert_eq!(u.min, Vec3::new(-1.0, -2.0, 0.0));
    assert_eq!(u.max, Vec3::new(5.0, 4.0, 6.0));
    assert_eq!(Aabb3::EMPTY.union(a), a);
    assert_eq!(a.union(Aabb3::EMPTY), a);

    // Verify transform against explicit 8-corner transformation including rotation + mirrored negative scale.
    let m = Mat4::from_scale_rotation_translation(
        Vec3::new(-2.0, 1.5, 0.5),
        Quat::from_euler(glam::EulerRot::YXZ, 0.7, -0.4, 0.25),
        Vec3::new(10.0, -3.0, 2.5),
    );
    let transformed = a.transform(m);
    assert!(transformed.is_valid());

    let corners = [
        Vec3::new(a.min.x, a.min.y, a.min.z),
        Vec3::new(a.max.x, a.min.y, a.min.z),
        Vec3::new(a.min.x, a.max.y, a.min.z),
        Vec3::new(a.max.x, a.max.y, a.min.z),
        Vec3::new(a.min.x, a.min.y, a.max.z),
        Vec3::new(a.max.x, a.min.y, a.max.z),
        Vec3::new(a.min.x, a.max.y, a.max.z),
        Vec3::new(a.max.x, a.max.y, a.max.z),
    ];
    let mut expected = Aabb3::EMPTY;
    for c in corners {
        expected.include_point(m.transform_point3(c));
    }
    assert!((transformed.min - expected.min).length() < 1e-4);
    assert!((transformed.max - expected.max).length() < 1e-4);
}

#[test]
fn material_desc_coverage_double_sided_and_dielectric_fresnel() {
    let std_opaque = MaterialDesc::Standard(StandardMaterialDesc::default());
    assert!(!std_opaque.is_transparent());
    assert!(!std_opaque.is_masked());
    assert!(!std_opaque.is_double_sided());
    assert_eq!(std_opaque.class_index(), 0);

    let std_trans = MaterialDesc::Standard(StandardMaterialDesc {
        alpha_mode: MaterialAlphaMode::TransparentPremultiplied,
        double_sided: true,
        ..Default::default()
    });
    assert!(std_trans.is_transparent());
    assert!(!std_trans.is_masked());
    assert!(std_trans.is_double_sided());

    let layered = MaterialDesc::LayeredSurface(LayeredSurfaceMaterialDesc::default());
    assert!(!layered.is_transparent());
    assert!(!layered.is_masked());
    assert!(layered.is_double_sided());
    assert!(layered.uses_screen_space_sss());
    assert_eq!(layered.class_index(), 1);

    let dome_desc = DielectricShellMaterialDesc {
        ior: 1.376,
        catchlights: AreaCatchlightDesc::studio_softbox_octabox([0.45, 0.52, 0.72], 1.0),
        ..Default::default()
    };
    assert!((dome_desc.ior - 1.376).abs() < 1e-6);
    assert!((dome_desc.fresnel_f0() - 0.02504).abs() < 1e-4);
    assert!((dome_desc.inv_ior() - (1.0 / 1.376)).abs() < 1e-6);
    let dome = MaterialDesc::DielectricShell(dome_desc);
    assert!(dome.is_transparent());
    assert!(!dome.is_masked());
    assert!(!dome.is_double_sided());
    assert_eq!(dome.transparent_sublayer(), 0);
    assert_eq!(dome.class_index(), 2);
    assert!(dome.specialization_flags().has_area_catchlights);
    assert!(!dome.specialization_flags().has_mucosal_zone);

    let meniscus_desc = DielectricShellMaterialDesc::liquid_meniscus_default();
    assert!((meniscus_desc.inv_ior() - (1.0 / 1.333)).abs() < 1e-6);
    let meniscus = MaterialDesc::DielectricShell(meniscus_desc);
    assert!(meniscus.is_transparent());
    assert!(!meniscus.is_masked());
    assert!(meniscus.is_double_sided());
    assert_eq!(meniscus.transparent_sublayer(), 1);
    assert!(!meniscus.specialization_flags().has_area_catchlights);

    let wet = MaterialDesc::WetSurface(WetSurfaceMaterialDesc::default());
    assert!(!wet.is_transparent());
    assert!(!wet.is_masked());
    assert!(wet.is_double_sided());
    assert_eq!(wet.class_index(), 3);

    let fiber = MaterialDesc::Fiber(FiberMaterialDesc::default());
    assert!(!fiber.is_transparent());
    assert!(fiber.is_masked());
    assert!(fiber.is_double_sided());
    assert_eq!(fiber.class_index(), 4);
    assert_eq!(
        fiber.alpha_mode(),
        MaterialAlphaMode::Mask {
            cutoff: 0.28,
            alpha_to_coverage: true,
        }
    );

    let unlit_mask = MaterialDesc::Unlit(UnlitMaterialDesc {
        color_linear: [1.0, 0.2, 0.1, 1.0],
        alpha_mode: MaterialAlphaMode::Mask {
            cutoff: 0.5,
            alpha_to_coverage: false,
        },
        ..Default::default()
    });
    assert!(!unlit_mask.is_transparent());
    assert!(unlit_mask.is_masked());
    assert!(!unlit_mask.is_double_sided());
    assert_eq!(unlit_mask.class_index(), 5);
}

#[test]
fn compositional_materials_precompute_invariants_and_specialization_flags() {
    // 1. ComposableTissueMaterialDesc: Copy, zero-heap, tubular invariants & dead-code specialization
    let mut tissue = ComposableTissueMaterialDesc::default();
    let mat_default = MaterialDesc::ComposableTissue(tissue);
    assert!(!mat_default.is_transparent());
    assert!(mat_default.is_double_sided());
    assert!(mat_default.uses_screen_space_sss());
    assert_eq!(mat_default.class_index(), 6);

    let flags0 = mat_default.specialization_flags();
    assert!(!flags0.has_vertex_displacement);
    assert!(flags0.has_tubular_relief); // genetic_vascularity = 0.35 > 0.01
    assert!(!flags0.has_scar);
    assert!(!flags0.has_landmarks);
    assert!(flags0.has_subsurface);
    assert_eq!(
        MaterialSpecializationFlags::from_bits(flags0.to_bits()),
        flags0
    );

    // Populate tubular network segments and scar/landmarks
    tissue.tubular_network.segments[0] = TubularSegmentDesc {
        kind: TubularSegmentKind::CylindricalVein,
        p0: [0.0, 0.0, 0.0],
        p1: [0.3, 0.4, 0.0], // length = 0.5 -> len_sq = 0.25 -> inv_len_sq = 4.0
        dir0: [0.0, 0.0, 1.0],
        dir1: [0.0, 0.0, 1.0],
        radii_weights: [1.0, 0.10, 1.0, 0.0],
        axial_bounds: [1.0, 0.0, 0.0, 1.0],
    };
    tissue.tubular_network.segments[1] = TubularSegmentDesc {
        kind: TubularSegmentKind::ClavicleRidge,
        p0: [0.1, 0.5, 0.1],
        p1: [0.1, 0.5, 0.1], // degenerate zero-length segment -> safe 0.0 inv_len_sq
        dir0: [0.0; 3],
        dir1: [0.0; 3],
        radii_weights: [0.007, 0.0, 0.6, 0.0],
        axial_bounds: [0.4, 0.7, 0.0, 0.0],
    };
    tissue.tubular_network.segment_count = 2;
    tissue.tubular_network.trunk_visibility = 0.35;
    tissue.tubular_network.relief_extrusion_m = 0.0004;
    tissue.tubular_network.tendon_definition = 0.30;
    tissue.surface.scar_intensity = 0.60;
    tissue.surface.radial_landmark_enabled = true;

    let inv = tissue.tubular_network.precompute_segment_invariants();
    assert!((inv[0].ab[0] - 0.3).abs() < 1e-6);
    assert!((inv[0].ab[1] - 0.4).abs() < 1e-6);
    assert!((inv[0].inv_len_sq - 4.0).abs() < 1e-5);
    assert_eq!(inv[1].inv_len_sq, 0.0);
    assert_eq!(inv[2].inv_len_sq, 0.0);

    let flags1 = MaterialDesc::ComposableTissue(tissue).specialization_flags();
    assert!(flags1.has_vertex_displacement);
    assert!(flags1.has_tubular_relief);
    assert!(flags1.has_micro_relief);
    assert!(flags1.has_scar);
    assert!(flags1.has_landmarks);
    assert!(flags1.has_clearcoat);
    assert!(flags1.has_mucosal_zone);
    assert_eq!(
        MaterialSpecializationFlags::from_bits(flags1.to_bits()),
        flags1
    );

    // Zeroing all optional lobes turns off corresponding specialization flags
    let mut flat_tissue = ComposableTissueMaterialDesc::default();
    flat_tissue.chromophores.genetic_vascularity = 0.0;
    flat_tissue.chromophores.sss_strength = 0.0;
    flat_tissue.surface.sebum_coat = 0.0;
    flat_tissue.surface.pore_relief = 0.0;
    flat_tissue.surface.age_wrinkles = 0.0;
    flat_tissue.surface.dynamic_strain_wrinkles = 0.0;
    flat_tissue.surface.mucosal_vermilion = 0.0;
    flat_tissue.surface.mucosal_wetness = 0.0;
    flat_tissue.surface.grazing_fuzz = 0.0;
    let flat_flags = MaterialDesc::ComposableTissue(flat_tissue).specialization_flags();
    assert!(!flat_flags.has_vertex_displacement);
    assert!(!flat_flags.has_tubular_relief);
    assert!(!flat_flags.has_micro_relief);
    assert!(!flat_flags.has_scar);
    assert!(!flat_flags.has_landmarks);
    assert!(!flat_flags.has_clearcoat);
    assert!(!flat_flags.has_subsurface);
    assert!(!flat_flags.has_mucosal_zone);

    // 2. RefractiveChamberMaterialDesc
    let chamber = RefractiveChamberMaterialDesc::default();
    assert!((chamber.inv_ior() - (1.0 / 1.376)).abs() < 1e-6);
    assert!((chamber.fresnel_f0() - 0.02504).abs() < 1e-4);
    let mat_chamber = MaterialDesc::RefractiveChamber(chamber);
    assert!(!mat_chamber.is_transparent());
    assert!(!mat_chamber.is_double_sided());
    assert!(!mat_chamber.uses_screen_space_sss());
    assert_eq!(mat_chamber.class_index(), 7);
    assert!(mat_chamber.specialization_flags().has_clearcoat);

    // 3. MineralizedWetSurfaceMaterialDesc
    let oral = MineralizedWetSurfaceMaterialDesc::default();
    let mat_oral = MaterialDesc::MineralizedWetSurface(oral);
    assert!(!mat_oral.is_transparent());
    assert!(mat_oral.is_double_sided());
    assert!(!mat_oral.uses_screen_space_sss());
    assert_eq!(mat_oral.class_index(), 8);
    let oral_flags = mat_oral.specialization_flags();
    assert!(oral_flags.has_micro_relief);
    assert!(oral_flags.has_clearcoat);
    assert!(oral_flags.has_subsurface);
    assert!(oral_flags.has_mucosal_zone);

    // 4. Mucosal-enabled meniscus DielectricShell
    let mut mucosal_meniscus = DielectricShellMaterialDesc::liquid_meniscus_default();
    mucosal_meniscus.mucosal_zone_enabled = true;
    let mm_flags = MaterialDesc::DielectricShell(mucosal_meniscus).specialization_flags();
    assert!(mm_flags.has_mucosal_zone);
    assert!(mm_flags.has_clearcoat);
    assert!(!mm_flags.has_area_catchlights);
}

#[test]
fn tonemap_mode_codes_are_stable() {
    let expected = [
        (0u8, TonemapMode::AgxPunchy),
        (1u8, TonemapMode::AgxNeutral),
        (2u8, TonemapMode::PbrNeutral),
        (3u8, TonemapMode::Gt7Uchimura),
        (4u8, TonemapMode::AcesFitted),
        (5u8, TonemapMode::HejlFilmic),
    ];
    for (code, mode) in expected {
        assert_eq!(mode.to_code(), code);
    }
}

#[test]
fn view_quality_revision_hash_is_deterministic_and_visually_sensitive() {
    let balanced = ViewQuality::balanced_default();
    let ultra = ViewQuality::ultra_default();

    assert_eq!(
        balanced.quality_revision_hash(),
        ViewQuality::balanced_default().quality_revision_hash()
    );
    assert_ne!(
        balanced.quality_revision_hash(),
        ultra.quality_revision_hash()
    );

    // -0.0 and +0.0 hash identically.
    let mut neg_zero = balanced;
    neg_zero.exposure_ev = -0.0;
    assert_eq!(
        balanced.quality_revision_hash(),
        neg_zero.quality_revision_hash()
    );

    // Active visual knobs invalidate hash.
    let mut exp_changed = balanced;
    exp_changed.exposure_ev = 0.5;
    assert_ne!(
        balanced.quality_revision_hash(),
        exp_changed.quality_revision_hash()
    );

    let mut tm_changed = balanced;
    tm_changed.tonemap = TonemapMode::PbrNeutral;
    assert_ne!(
        balanced.quality_revision_hash(),
        tm_changed.quality_revision_hash()
    );

    let mut shadow_changed = balanced;
    shadow_changed.shadow_map_size = 4096;
    assert_ne!(
        balanced.quality_revision_hash(),
        shadow_changed.quality_revision_hash()
    );
    assert_ne!(
        balanced.shadow_quality_hash(),
        shadow_changed.shadow_quality_hash()
    );

    // Inactive sub-knobs (DoF disabled, SSR disabled, TAA inactive in MSAA4x) do NOT cause spurious invalidation.
    let mut inactive_knobs = balanced;
    inactive_knobs.dof_focus_distance = 4.2;
    inactive_knobs.ssr_stride = 4.0;
    inactive_knobs.taa_feedback = 0.25;
    assert_eq!(
        balanced.quality_revision_hash(),
        inactive_knobs.quality_revision_hash()
    );

    // Once enabled, changing the sub-knob DOES invalidate the hash.
    let mut dof_a = balanced;
    dof_a.dof_enabled = true;
    let mut dof_b = dof_a;
    dof_b.dof_focus_distance = 3.5;
    assert_ne!(dof_a.quality_revision_hash(), dof_b.quality_revision_hash());
}

#[test]
fn light_shadow_key_hash_tracks_shadow_geometry_and_ignores_intensity_color() {
    let dir_off = LightDesc3D::Directional {
        direction: Vec3::new(-0.4, -0.7, -0.6),
        color_linear: [1.0, 1.0, 1.0],
        intensity_lux: 85_000.0,
        cast_shadows: false,
        shadow_bias: 0.0008,
        shadow_normal_bias: 0.002,
        shadow_resolution_hint: 2048,
        bulb_radius: 0.02,
    };
    assert_eq!(dir_off.shadow_key_hash(), 0);
    assert!(dir_off.bounding_aabb().is_none());

    let dir_on = LightDesc3D::Directional {
        direction: Vec3::new(-0.4, -0.7, -0.6),
        color_linear: [1.0, 1.0, 1.0],
        intensity_lux: 85_000.0,
        cast_shadows: true,
        shadow_bias: 0.0008,
        shadow_normal_bias: 0.002,
        shadow_resolution_hint: 2048,
        bulb_radius: 0.02,
    };
    let h_base = dir_on.shadow_key_hash();
    assert_ne!(h_base, 0);

    // Changing color or intensity alone must NOT invalidate shadow map cache (§3).
    let dir_recolored = LightDesc3D::Directional {
        direction: Vec3::new(-0.8, -1.4, -1.2), // same normalized direction!
        color_linear: [0.6, 0.8, 1.0],
        intensity_lux: 12_000.0,
        cast_shadows: true,
        shadow_bias: 0.0008,
        shadow_normal_bias: 0.002,
        shadow_resolution_hint: 2048,
        bulb_radius: 0.02,
    };
    assert_eq!(h_base, dir_recolored.shadow_key_hash());

    // Rotating direction or changing shadow resolution MUST change shadow key.
    let dir_rotated = LightDesc3D::Directional {
        direction: Vec3::new(0.4, -0.7, -0.6),
        color_linear: [1.0, 1.0, 1.0],
        intensity_lux: 85_000.0,
        cast_shadows: true,
        shadow_bias: 0.0008,
        shadow_normal_bias: 0.002,
        shadow_resolution_hint: 2048,
        bulb_radius: 0.02,
    };
    assert_ne!(h_base, dir_rotated.shadow_key_hash());

    let spot = LightDesc3D::Spot {
        position: Vec3::new(0.0, 2.5, 2.0),
        direction: Vec3::new(0.0, -0.6, -0.8),
        color_linear: [1.0, 0.95, 0.9],
        intensity_lumens: 3000.0,
        range: 8.0,
        inner_cone_rad: 0.3,
        outer_cone_rad: 0.65,
        cast_shadows: true,
        shadow_bias: 0.001,
        shadow_normal_bias: 0.002,
        shadow_resolution_hint: 1024,
        bulb_radius: 0.05,
    };
    assert_ne!(spot.shadow_key_hash(), 0);
    assert_ne!(spot.shadow_key_hash(), h_base);
    let spot_bounds = spot.bounding_aabb().unwrap();
    assert_eq!(spot_bounds.center(), Vec3::new(0.0, 2.5, 2.0));
    assert_eq!(spot_bounds.half_extents(), Vec3::splat(8.0));
}

#[test]
fn vertex_streams_and_mesh_validation_enforce_clean_attributes() {
    let mut streams = VertexStreams {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        normals: vec![[0.0, 0.0, 1.0]; 3],
        tangents: vec![[1.0, 0.0, 0.0, 1.0]; 3],
        uv0: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        uv1: Vec::new(),
        color0: Vec::new(),
        surface_attrs: Some(SurfaceAttributes::default_for_vertex_count(3)),
        fiber_attrs: None,
    };
    assert!(streams.is_valid());
    assert!(streams.validate_tangents());

    let mesh = MeshCreate {
        mesh_id: MeshId(7),
        topology_revision: 1,
        vertex_revision: 1,
        bounds: streams.compute_bounds(),
        streams: streams.clone(),
        indices: IndexData::U16(vec![0, 1, 2]),
    };
    assert!(mesh.is_valid());
    assert_eq!(mesh.indices.len(), 3);
    assert_eq!(mesh.indices.triangle_count(), 1);
    assert_eq!(mesh.indices.byte_len(), 6);

    // Out-of-range index is rejected.
    let mut bad_idx = mesh.clone();
    bad_idx.indices = IndexData::U32(vec![0, 1, 5]);
    assert!(!bad_idx.is_valid());

    // Overloaded/non-orthonormal tangent handedness is caught.
    streams.tangents[0] = [0.2, 0.1, 0.0, 0.42];
    assert!(!streams.validate_tangents());

    // Mismatched surface attribute count is rejected.
    streams.tangents = vec![[1.0, 0.0, 0.0, -1.0]; 3];
    assert!(streams.validate_tangents());
    streams.surface_attrs = Some(SurfaceAttributes {
        reference_pos: Vec::new(),
        strain: vec![0.0; 3],
        has_reference_pos: true, // invalid: has_reference_pos requires reference_pos.len() == 3
        layer_masks: Vec::new(),
        region_uv: Vec::new(),
    });
    assert!(!streams.is_valid());

    // FiberAttributes validation.
    streams.surface_attrs = None;
    streams.fiber_attrs = Some(FiberAttributes::default_for_vertex_count(3));
    assert!(streams.is_valid());
    streams.fiber_attrs = Some(FiberAttributes::default_for_vertex_count(2));
    assert!(!streams.is_valid());
}

#[test]
fn projection_desc_uses_right_handed_zero_to_one_depth() {
    let persp = ProjectionDesc::Perspective {
        fov_y_rad: 45.0_f32.to_radians(),
        near: 0.1,
        far: 100.0,
    };
    let p_mat = persp.projection_matrix(16.0 / 9.0);
    let z_near = p_mat.project_point3(Vec3::new(0.0, 0.0, -0.1)).z;
    let z_far = p_mat.project_point3(Vec3::new(0.0, 0.0, -100.0)).z;
    assert!(z_near.abs() < 1e-4, "expected near -> 0.0, got {z_near}");
    assert!(
        (z_far - 1.0).abs() < 1e-4,
        "expected far -> 1.0, got {z_far}"
    );

    let ortho = ProjectionDesc::Orthographic {
        half_height: 2.0,
        near: 0.5,
        far: 20.5,
    };
    assert!(ortho.is_orthographic());
    let o_mat = ortho.projection_matrix(1.0);
    let oz_near = o_mat.project_point3(Vec3::new(0.0, 0.0, -0.5)).z;
    let oz_far = o_mat.project_point3(Vec3::new(0.0, 0.0, -20.5)).z;
    assert!(
        oz_near.abs() < 1e-4,
        "expected ortho near -> 0.0, got {oz_near}"
    );
    assert!(
        (oz_far - 1.0).abs() < 1e-4,
        "expected ortho far -> 1.0, got {oz_far}"
    );
}

#[test]
fn mesh_update_surface_packing_scene_delta_and_view_request_helpers() {
    let surface = SurfaceAttributes {
        reference_pos: vec![[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        strain: vec![-0.25, 0.35],
        has_reference_pos: true,
        layer_masks: vec![[0.5, 0.1, 0.8, 0.2]; 2],
        region_uv: vec![[0.0, 1.0]; 2],
    };
    let packed = surface.packed_reference_pos_strain();
    assert_eq!(packed, vec![[0.1, 0.2, 0.3, -0.25], [0.4, 0.5, 0.6, 0.35]]);

    let upd = MeshUpdate {
        mesh_id: MeshId(1),
        topology_revision: 1,
        vertex_revision: 2,
        positions: Some(vec![[0.0; 3]; 2]),
        normals: Some(vec![[0.0, 1.0, 0.0]; 2]),
        tangents: None,
        color0: None,
        uv1: None,
        surface_attrs: Some(surface),
        fiber_attrs: None,
        bounds: Aabb3::from_positions(&[[0.0; 3], [1.0, 1.0, 1.0]]),
    };
    assert!(!upd.is_empty());
    assert!(upd.validate_against_vertex_count(2));
    assert!(!upd.validate_against_vertex_count(3));

    let delta = SceneDelta3D::new(SceneId::PRIMARY, 1);
    assert!(delta.is_empty());

    let mut req = ViewRequest3D {
        extent_px: Extent2D::new(1280, 720),
        ..Default::default()
    };
    req.quality.internal_resolution_scale = 0.75;
    assert_eq!(req.effective_internal_extent(), Extent2D::new(960, 540));
    assert!((req.aspect_ratio() - (1280.0 / 720.0)).abs() < 1e-5);

    req.extent_px = Extent2D::ZERO;
    assert_eq!(req.effective_internal_extent(), Extent2D::ZERO);
    assert!(RequestViewResult::WouldBlock.is_would_block());
    assert!(RequestViewResult::WouldBlock.presented().is_none());
}

#[test]
fn p3_camera_degenerate_configurations_produce_valid_deterministic_matrices() {
    let assert_orthonormal_view = |cam: CameraDesc, label: &str| {
        let v = cam.view_matrix();
        let v2 = cam.view_matrix();
        assert_eq!(v, v2, "{label}: view_matrix must be deterministic");
        for col in v.to_cols_array() {
            assert!(
                col.is_finite(),
                "{label}: non-finite view matrix entry {col}"
            );
        }
        let r0 = Vec3::new(v.x_axis.x, v.y_axis.x, v.z_axis.x);
        let r1 = Vec3::new(v.x_axis.y, v.y_axis.y, v.z_axis.y);
        let r2 = Vec3::new(v.x_axis.z, v.y_axis.z, v.z_axis.z);
        assert!(
            (r0.length() - 1.0).abs() < 1e-4,
            "{label}: row0 len={}",
            r0.length()
        );
        assert!(
            (r1.length() - 1.0).abs() < 1e-4,
            "{label}: row1 len={}",
            r1.length()
        );
        assert!(
            (r2.length() - 1.0).abs() < 1e-4,
            "{label}: row2 len={}",
            r2.length()
        );
        assert!(r0.dot(r1).abs() < 1e-4, "{label}: r0.r1={}", r0.dot(r1));
        assert!(r0.dot(r2).abs() < 1e-4, "{label}: r0.r2={}", r0.dot(r2));
        assert!(r1.dot(r2).abs() < 1e-4, "{label}: r1.r2={}", r1.dot(r2));
        let det = Mat4::from_cols(
            r0.extend(0.0),
            r1.extend(0.0),
            r2.extend(0.0),
            glam::Vec4::W,
        )
        .determinant();
        assert!(
            (det - 1.0).abs() < 1e-4,
            "{label}: view rotation must be proper SO(3) det=+1, got {det}"
        );

        let vp = cam.view_projection_matrix(16.0 / 9.0);
        for col in vp.to_cols_array() {
            assert!(col.is_finite(), "{label}: non-finite VP entry {col}");
        }
        assert!(
            vp.determinant().abs() > 1e-8,
            "{label}: VP must be invertible"
        );

        let (orig, dir) = cam.ray_from_uv(0.5, 0.5, 16.0 / 9.0);
        assert!(
            orig.is_finite() && dir.is_finite(),
            "{label}: ray must be finite"
        );
        assert!(
            (dir.length() - 1.0).abs() < 1e-4,
            "{label}: ray must be unit length"
        );
    };

    // Non-degenerate matches standard glam look_at_mat4 exactly
    let standard_cam = CameraDesc::default();
    let diff = (standard_cam.view_matrix()
        - glam::camera::rh::view::look_at_mat4(
            standard_cam.eye,
            standard_cam.target,
            standard_cam.up,
        ))
    .to_cols_array()
    .into_iter()
    .fold(0.0_f32, |m, x| m.max(x.abs()));
    assert!(
        diff < 1e-5,
        "non-degenerate camera must match look_at_mat4: diff={diff}"
    );
    assert_orthonormal_view(standard_cam, "standard");

    // 1. eye == target (zero look vector)
    assert_orthonormal_view(
        CameraDesc {
            eye: Vec3::new(1.5, 2.0, -3.0),
            target: Vec3::new(1.5, 2.0, -3.0),
            up: Vec3::Y,
            ..Default::default()
        },
        "eye_eq_target",
    );

    // 2. Top-down nadir (forward = -Y, up = +Y -> collinear opposite)
    assert_orthonormal_view(
        CameraDesc {
            eye: Vec3::new(0.0, 5.0, 0.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            ortho_half_height: Some(2.0),
            ..Default::default()
        },
        "top_down_collinear",
    );

    // 3. Bottom-up zenith (forward = +Y, up = +Y -> collinear parallel)
    assert_orthonormal_view(
        CameraDesc {
            eye: Vec3::new(0.0, -5.0, 0.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            ..Default::default()
        },
        "bottom_up_collinear",
    );

    // 4. Near-collinear epsilon (1e-6 off axis) & arbitrary Z collinearity
    assert_orthonormal_view(
        CameraDesc {
            eye: Vec3::new(1e-6, 5.0, 0.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            ..Default::default()
        },
        "near_collinear",
    );
    assert_orthonormal_view(
        CameraDesc {
            eye: Vec3::new(0.0, 0.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::NEG_Z,
            ..Default::default()
        },
        "z_collinear",
    );

    // 5. Zero up vector, degenerate FOV / near >= far / NaN inputs
    assert_orthonormal_view(
        CameraDesc {
            eye: Vec3::new(0.0, 1.0, 3.0),
            target: Vec3::ZERO,
            up: Vec3::ZERO,
            fov_y_rad: 0.0,
            near: -1.0,
            far: -2.0,
            ..Default::default()
        },
        "zero_up_and_degenerate_proj",
    );
    assert_orthonormal_view(
        CameraDesc {
            eye: Vec3::splat(f32::NAN),
            target: Vec3::splat(f32::INFINITY),
            up: Vec3::splat(f32::NAN),
            fov_y_rad: f32::NAN,
            near: f32::NAN,
            far: f32::NAN,
            ..Default::default()
        },
        "nan_inputs",
    );
}

#[test]
fn p3_radiance_hdr_rgbe_uncompressed_and_rle_decoding_and_textured_materials() {
    let tex_a = TextureViewId {
        slot: 3,
        generation: 1,
    };
    let std_mat = StandardMaterialDesc {
        base_color_texture: Some(tex_a),
        normal_texture: Some(tex_a),
        metallic_roughness_occlusion_texture: Some(tex_a),
        occlusion_strength: 0.8,
        emissive_texture: Some(tex_a),
        use_vertex_color: true,
        ..Default::default()
    };
    assert_eq!(std_mat.base_color_texture, Some(tex_a));
    assert!(std_mat.use_vertex_color);
    let std_flags = MaterialDesc::Standard(std_mat).specialization_flags();
    assert!(std_flags.has_albedo_tex);
    assert!(std_flags.has_normal_tex);
    assert!(std_flags.has_orm_tex);
    assert!(std_flags.has_emissive_tex);

    let unlit_mat = UnlitMaterialDesc {
        color_texture: Some(tex_a),
        use_vertex_color: true,
        double_sided: true,
        ..Default::default()
    };
    assert!(MaterialDesc::Unlit(unlit_mat).is_double_sided());
    assert!(
        MaterialDesc::Unlit(unlit_mat)
            .specialization_flags()
            .has_albedo_tex
    );

    // 1. Uncompressed 4x2 Radiance HDR (`e = 128` -> `scale = 2^-8 = 1/256`)
    let mut hdr_uncomp = Vec::new();
    hdr_uncomp
        .extend_from_slice(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nEXPOSURE=0.5\n\n-Y 2 +X 4\n");
    for i in 0..8u8 {
        if i == 0 {
            hdr_uncomp.extend_from_slice(&[0, 0, 0, 0]); // exact zero
        } else {
            hdr_uncomp.extend_from_slice(&[128, 64, 32, 128]);
        }
    }
    let (uw, uh, upx) = decode_radiance_hdr_rgbe(&hdr_uncomp).unwrap();
    assert_eq!((uw, uh), (4, 2));
    assert_eq!(upx[0], [0.0, 0.0, 0.0]);
    // (128.5 / 256.0) / 0.5 == 128.5 / 128.0 ≈ 1.0039
    assert!((upx[1][0] - (128.5 / 128.0)).abs() < 1e-4);

    // 2. Adaptive RLE 8x1 Radiance HDR (`[2, 2, 0, 8]` + 4 RLE runs of 8 identical bytes `[128+8, val]`)
    let mut hdr_rle = Vec::new();
    hdr_rle.extend_from_slice(b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 8\n");
    hdr_rle.extend_from_slice(&[2, 2, 0, 8]);
    hdr_rle.extend_from_slice(&[128 + 8, 255]); // R = 255
    hdr_rle.extend_from_slice(&[128 + 8, 127]); // G = 127
    hdr_rle.extend_from_slice(&[128 + 8, 0]); // B = 0
    hdr_rle.extend_from_slice(&[128 + 8, 130]); // E = 130 -> 2^(130 - 136) = 1/64 -> R ≈ 255.5 / 64 ≈ 3.992
    let (rw, rh, rpx) = decode_radiance_hdr_rgbe(&hdr_rle).unwrap();
    assert_eq!((rw, rh), (8, 1));
    assert!((rpx[0][0] - (255.5 / 64.0)).abs() < 1e-3);
    assert_eq!(rpx[0], rpx[7]);

    // Malformed header rejected cleanly
    assert!(decode_radiance_hdr_rgbe(b"NOT_HDR").is_err());
}
