//! Exact 16-byte-aligned GPU ABI structs, binding slots, specialization constants, and bitflags
//! matching `shaders/common_shared.h` 1:1 across Metal 3.1 and Vulkan 1.4.

use bytemuck::{Pod, Zeroable};
use primat_view3d::{DebugViewMode, MAX_LOCALIZED_TISSUE_SPOTS, MAX_TUBULAR_SEGMENTS};

// ============================================================================
// Constants & Enumerations (matching shaders/common_shared.h)
// ============================================================================

pub const LIGHT_KIND_DIRECTIONAL: u32 = 0;
pub const LIGHT_KIND_POINT: u32 = 1;
pub const LIGHT_KIND_SPOT: u32 = 2;

pub const SHADOW_TYPE_PCF3X3: u32 = 0;
pub const SHADOW_TYPE_PCSS: u32 = 1;

pub const MAT_CLASS_STANDARD: u32 = 0;
pub const MAT_CLASS_LAYERED_SURFACE: u32 = 1;
pub const MAT_CLASS_DIELECTRIC_SHELL: u32 = 2;
pub const MAT_CLASS_WET_SURFACE: u32 = 3;
pub const MAT_CLASS_FIBER: u32 = 4;
pub const MAT_CLASS_UNLIT: u32 = 5;
pub const MAT_CLASS_COMPOSABLE_TISSUE: u32 = 6;
pub const MAT_CLASS_REFRACTIVE_CHAMBER: u32 = 7;
pub const MAT_CLASS_MINERALIZED_WET: u32 = 8;

pub const SHELL_MODE_REFRACTIVE_DOME: u32 = 0;
pub const SHELL_MODE_LIQUID_MENISCUS: u32 = 1;

pub const TUBULAR_KIND_DISABLED: u32 = 0;
pub const TUBULAR_KIND_CYLINDRICAL_VEIN: u32 = 1;
pub const TUBULAR_KIND_PLANAR_ARCH_VEIN: u32 = 2;
pub const TUBULAR_KIND_GAUSSIAN_SPOT_VEIN: u32 = 3;
pub const TUBULAR_KIND_LINEAR_TENDON: u32 = 4;
pub const TUBULAR_KIND_ACHILLES_TENDON: u32 = 5;
pub const TUBULAR_KIND_CERVICAL_TENDON: u32 = 6;
pub const TUBULAR_KIND_CLAVICLE_RIDGE: u32 = 7;

// Compile-time shader specialization constant indices (`[[function_constant(N)]]` / `constant_id = N`)
pub const FC_HAS_VERTEX_DISPLACEMENT: usize = 0;
pub const FC_HAS_TUBULAR_RELIEF: usize = 1;
pub const FC_HAS_MICRO_RELIEF: usize = 2;
pub const FC_HAS_SCAR: usize = 3;
pub const FC_HAS_LANDMARKS: usize = 4;
pub const FC_HAS_CLEARCOAT: usize = 5;
pub const FC_HAS_SUBSURFACE: usize = 6;
pub const FC_HAS_AREA_CATCHLIGHTS: usize = 7;
pub const FC_HAS_MUCOSAL_ZONE: usize = 8;
pub const FC_HAS_ALBEDO_TEX: usize = 9;
pub const FC_HAS_NORMAL_TEX: usize = 10;
pub const FC_HAS_ORM_TEX: usize = 11;
pub const FC_HAS_EMISSIVE_TEX: usize = 12;
pub const FC_ALPHA_MASKED: usize = 13;
pub const FC_HAS_LOCALIZED_SPOTS: usize = 14;
pub const FC_SPECIALIZATION_COUNT: usize = 15;

pub const DEBUG_VIEW_FINAL: u32 = 0;
pub const DEBUG_VIEW_ALBEDO: u32 = 1;
pub const DEBUG_VIEW_WORLD_NORMAL: u32 = 2;
pub const DEBUG_VIEW_ROUGHNESS: u32 = 3;
pub const DEBUG_VIEW_ROUGHNESS_METALLIC: u32 = 3;
pub const DEBUG_VIEW_METALLIC: u32 = 4;
pub const DEBUG_VIEW_OVERDRAW: u32 = 4;
pub const DEBUG_VIEW_AO: u32 = 5;
pub const DEBUG_VIEW_DIRECT_LIGHT: u32 = 6;
pub const DEBUG_VIEW_SCREEN_VELOCITY: u32 = 6;
pub const DEBUG_VIEW_INDIRECT_IBL: u32 = 7;
pub const DEBUG_VIEW_SSR_CONFIDENCE: u32 = 7;
pub const DEBUG_VIEW_SHADOW: u32 = 8;
pub const DEBUG_VIEW_EMISSIVE_SSS: u32 = 9;
pub const DEBUG_VIEW_SUBSURFACE_MASK: u32 = 9;
pub const DEBUG_VIEW_FIBER_GEOMETRY: u32 = 10;
pub const DEBUG_VIEW_FIBER_FLAT_UNLIT: u32 = 11;
pub const DEBUG_VIEW_FIBER_COVERAGE: u32 = 12;
pub const DEBUG_VIEW_FIBER_STRAND_ID: u32 = 13;
pub const DEBUG_VIEW_FIBER_DIFFUSE: u32 = 14;
pub const DEBUG_VIEW_FIBER_SPECULAR: u32 = 15;
pub const DEBUG_VIEW_FIBER_TRANSMISSION: u32 = 16;
pub const DEBUG_VIEW_LINEAR_DEPTH: u32 = 17;
pub const DEBUG_VIEW_WIREFRAME: u32 = 18;
pub const DEBUG_VIEW_POINT_CLOUD: u32 = 19;
pub const DEBUG_VIEW_CLAY: u32 = 20;
pub const DEBUG_VIEW_XRAY: u32 = 21;

pub const FRAME_FLAG_HAS_SCREEN_AO: u32 = 1 << 0;
pub const FRAME_FLAG_HAS_CONTACT_SHADOWS: u32 = 1 << 1;
pub const FRAME_FLAG_HAS_SSR: u32 = 1 << 2;
pub const FRAME_FLAG_HAS_TAA: u32 = 1 << 3;
pub const FRAME_FLAG_HAS_BENT_NORMALS: u32 = 1 << 4;
pub const FRAME_FLAG_HAS_SCREEN_SSS: u32 = 1 << 5;
pub const FRAME_FLAG_MSAA4X: u32 = 1 << 6;
pub const FRAME_FLAG_MSAA_ACTIVE: u32 = 1 << 7;

pub const PART_FLAG_MIRRORED_WINDING: u32 = 1 << 0;
pub const PART_FLAG_RECEIVE_SSR: u32 = 1 << 1;
pub const PART_FLAG_SCREEN_SSS: u32 = 1 << 2;
pub const PART_FLAG_ALPHA_MASKED: u32 = 1 << 3;
pub const PART_FLAG_TRANSPARENT: u32 = 1 << 4;
pub const PART_FLAG_ALPHA_TO_COVERAGE: u32 = 1 << 5;
pub const PART_FLAG_INDEX_U16: u32 = 1 << 6;

pub const STD_TEX_FLAG_ALBEDO: u32 = 1 << 0;
pub const STD_TEX_FLAG_NORMAL: u32 = 1 << 1;
pub const STD_TEX_FLAG_ORM: u32 = 1 << 2;
pub const STD_TEX_FLAG_USE_VERTEX_COLOR: u32 = 1 << 3;
pub const STD_TEX_FLAG_EMISSIVE: u32 = 1 << 4;

pub const POST_FLAG_SPATIAL_AA: u32 = 1 << 0;
pub const POST_FLAG_CAS: u32 = 1 << 1;
pub const POST_FLAG_BLOOM: u32 = 1 << 2;
pub const POST_FLAG_DOF: u32 = 1 << 3;
pub const POST_FLAG_LUMINANCE_SCALING: u32 = 1 << 4;
pub const POST_FLAG_GAMUT_MAPPING: u32 = 1 << 5;
pub const POST_FLAG_VIGNETTE: u32 = 1 << 6;
pub const POST_FLAG_DITHER: u32 = 1 << 7;
pub const POST_FLAG_PREMULTIPLIED_OUT: u32 = 1 << 8;

pub const TONEMAPPER_AGX_PUNCHY: u32 = 0;
pub const TONEMAPPER_AGX_NEUTRAL: u32 = 1;
pub const TONEMAPPER_PBR_NEUTRAL: u32 = 2;
pub const TONEMAPPER_GT7_UCHIMURA: u32 = 3;
pub const TONEMAPPER_ACES_FITTED: u32 = 4;
pub const TONEMAPPER_HEJL_FILMIC: u32 = 5;

// ============================================================================
// Canonical Binding Indices (matching shaders/common_shared.h)
// ============================================================================

pub const R3D_VB_BASE: usize = 0;
pub const R3D_VB_AUX: usize = 1;
pub const R3D_VB_FRAME: usize = 2;
pub const R3D_VB_PART: usize = 3;
pub const R3D_VB_TISSUE_MATERIALS: usize = 4;
pub const R3D_VB_SHADOW_PASS: usize = 5;
pub const R3D_VB_PREV_BASE: usize = 5;

pub const R3D_FB_FRAME: usize = 0;
pub const R3D_FB_PART: usize = 1;
pub const R3D_FB_LIGHTS: usize = 2;
pub const R3D_FB_SHADOWS: usize = 3;
pub const R3D_FB_MATERIALS: usize = 4;
pub const R3D_FB_LIGHT_INDICES: usize = 5;

pub const R3D_FT_IBL_CUBE: usize = 0;
pub const R3D_FT_DFG_LUT: usize = 1;
pub const R3D_FT_SSS_LUT: usize = 2;
pub const R3D_FT_SHADOW_MAPS: usize = 3;
pub const R3D_FT_SCREEN_AO: usize = 4;
pub const R3D_FT_ALBEDO_TEX: usize = 5;
pub const R3D_FT_NORMAL_TEX: usize = 6;
pub const R3D_FT_ORM_TEX: usize = 7;
pub const R3D_FT_EMISSIVE_TEX: usize = 8;

pub const R3D_FS_LINEAR_CLAMP: usize = 0;
pub const R3D_FS_LINEAR_REPEAT: usize = 1;
pub const R3D_FS_SHADOW_CMP: usize = 2;

/// Maximum simultaneous shadow-casting lights backed by the per-scene `depth2d_array<float>`.
pub const MAX_SHADOW_MAPS: usize = 4;

/// Default ISO 12232 camera pre-exposure (`f/4.0, 1/52s, ISO 100` -> `1 / (1.2 * 832)`).
pub const DEFAULT_PRE_EXPOSURE: f32 = 1.0 / (1.2 * 832.0);

/// Default base IBL intensity calibrated in cd/m^2 for the ISO 12232 camera (`L_max = 998.4 cd/m^2`).
pub const DEFAULT_BASE_IBL_INTENSITY: f32 = 290.0;

/// Maps `primat-view3d`'s `DebugViewMode` onto `shaders/common_shared.h`'s `kDebugView*` codes.
#[inline]
pub const fn debug_view_mode_to_gpu(mode: DebugViewMode) -> u32 {
    match mode {
        DebugViewMode::Final => DEBUG_VIEW_FINAL,
        DebugViewMode::BaseColor => DEBUG_VIEW_ALBEDO,
        DebugViewMode::WorldNormal => DEBUG_VIEW_WORLD_NORMAL,
        DebugViewMode::RoughnessMetallic => DEBUG_VIEW_ROUGHNESS_METALLIC,
        DebugViewMode::CombinedAo => DEBUG_VIEW_AO,
        DebugViewMode::ShadowFactor => DEBUG_VIEW_SHADOW,
        DebugViewMode::SubsurfaceMask => DEBUG_VIEW_SUBSURFACE_MASK,
        DebugViewMode::ScreenVelocity => DEBUG_VIEW_SCREEN_VELOCITY,
        DebugViewMode::SsrConfidence => DEBUG_VIEW_SSR_CONFIDENCE,
        DebugViewMode::Overdraw => DEBUG_VIEW_OVERDRAW,
        DebugViewMode::FiberRawGeometry => DEBUG_VIEW_FIBER_GEOMETRY,
        DebugViewMode::FiberFlatUnlit => DEBUG_VIEW_FIBER_FLAT_UNLIT,
        DebugViewMode::FiberAnalyticalCoverage => DEBUG_VIEW_FIBER_COVERAGE,
        DebugViewMode::FiberStrandSegmentId => DEBUG_VIEW_FIBER_STRAND_ID,
        DebugViewMode::FiberDiffuseOnly => DEBUG_VIEW_FIBER_DIFFUSE,
        DebugViewMode::FiberSpecularOnly => DEBUG_VIEW_FIBER_SPECULAR,
        DebugViewMode::FiberTransmissionOnly => DEBUG_VIEW_FIBER_TRANSMISSION,
        DebugViewMode::LinearDepth => DEBUG_VIEW_LINEAR_DEPTH,
        DebugViewMode::Wireframe => DEBUG_VIEW_WIREFRAME,
        DebugViewMode::PointCloud => DEBUG_VIEW_POINT_CLOUD,
        DebugViewMode::Clay => DEBUG_VIEW_CLAY,
        DebugViewMode::XRay => DEBUG_VIEW_XRAY,
    }
}

// ============================================================================
// Shared Host <-> GPU POD Structs (16-byte aligned, matching shaders/common_shared.h)
// ============================================================================

/// Buffer 0: Base vertex stream (80 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuBaseVertex {
    pub pos_pad: [f32; 4],
    pub normal_pad: [f32; 4],
    pub tangent_w: [f32; 4],
    pub color0: [f32; 4],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
}

/// Buffer 1: Optional semantic auxiliary stream (32 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuAuxVertex {
    pub attr0: [f32; 4],
    pub attr1: [f32; 4],
}

/// Per-view / per-frame uniforms (832 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct FrameUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub unjittered_view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub view_mat: [[f32; 4]; 4],
    pub proj_mat: [[f32; 4]; 4],
    pub inv_proj: [[f32; 4]; 4],
    pub camera_pos_fov: [f32; 4],
    pub camera_near_far_aspect_focus: [f32; 4],
    pub viewport_size_inv: [f32; 4],
    pub jitter_prev_curr: [f32; 4],
    pub env_params: [f32; 4],
    pub skybox_color: [f32; 4],
    pub sh_irradiance: [[f32; 4]; 9],
    pub light_count_shadow_count_debug_mode_flags: [u32; 4],
    pub ao_ssr_params: [f32; 4],
    pub contact_ssr_params: [f32; 4],
    pub key_light_dir_shadow: [f32; 4],
    pub post_params0: [f32; 4],
    pub post_params1: [f32; 4],
    pub post_params2: [f32; 4],
    pub post_params3: [f32; 4],
    pub post_flags_and_counts: [u32; 4],
}

/// Per-part / draw instance uniforms (224 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct PartUniforms {
    pub world_mat: [[f32; 4]; 4],
    pub prev_world_mat: [[f32; 4]; 4],
    pub normal_mat: [[f32; 4]; 4],
    pub material_index_flags: [u32; 4],
    pub light_slice_and_ids: [u32; 4],
}

/// Photometric light record in storage buffer (80 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuLight {
    pub pos_or_dir_kind: [f32; 4],
    pub color_intensity: [f32; 4],
    pub spot_dir_range: [f32; 4],
    pub cones_shadow_idx: [f32; 4],
    pub shadow_bias_normal_penumbra: [f32; 4],
}

/// Shadow cascade / light shadow map record (80 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuShadowCascade {
    pub light_view_proj: [[f32; 4]; 4],
    pub texel_size_bias_type: [f32; 4],
}

/// Shadow pass push uniforms (96 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct ShadowPassUniforms {
    pub light_view_proj: [[f32; 4]; 4],
    pub light_dir_or_pos_ortho: [f32; 4],
    pub params: [f32; 4],
}

/// Class 0: General metallic-roughness PBR material (64 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuStandardMaterial {
    pub base_color: [f32; 4],
    pub surface_params: [f32; 4],
    pub emissive_color: [f32; 4],
    pub clearcoat_and_flags: [f32; 4],
}

/// Class 1: General-purpose multi-layer subsurface + dual-lobe specular + micro-relief surface (80 bytes).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuLayeredSurfaceMaterial {
    pub base_color_rough: [f32; 4],
    pub sss_color_strength: [f32; 4],
    pub translucency_thickness_coat: [f32; 4],
    pub micro_relief_fuzz_pad: [f32; 4],
    pub secondary_color_rough: [f32; 4],
}

/// Class 2: Transparent dielectric shell / liquid meniscus with CPU-precomputed Fresnel/IOR,
/// analytical area-emitter catchlights, and optional mucosal zone (192 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuDielectricShellMaterial {
    /// `xyz = normalized highlight_dir`, `w = highlight_intensity`
    pub highlight_dir_intensity: [f32; 4],
    /// `x = ior`, `y = roughness`, `z = clearcoat`, `w = clearcoat_roughness`
    pub optical_params: [f32; 4],
    /// `x = fresnel_f0` (CPU-precomputed), `y = inv_ior` (CPU-precomputed), `z = min_opacity`, `w = max_opacity`
    pub fresnel_and_opacity: [f32; 4],
    /// `rgb = tint_linear`, `w = mode` (`0.0 = Dome`, `1.0 = Meniscus`)
    pub tint_and_mode: [f32; 4],
    /// `x = mucosal_roughness`, `y = mucosal_clearcoat`, `z = mucosal_clearcoat_roughness`, `w = mucosal_enabled (0/1)`
    pub mucosal_params: [f32; 4],
    /// `xyz = mucosal_warm_shift_rgb`, `w = mucosal_reflectance`
    pub mucosal_shift_refl: [f32; 4],
    /// `xyz = normalized catchlights.key_light_dir`, `w = enabled ? catchlights.intensity : 0.0`
    pub catch_key_dir_intensity: [f32; 4],
    /// `xy = primary_half_size`, `z = primary_corner_radius`, `w = primary_baffle`
    pub catch_primary_geom: [f32; 4],
    /// `xyz = primary_color_rgb`, `w = secondary_intensity_scale`
    pub catch_primary_color_sec_scale: [f32; 4],
    /// `xy = mullion_weights`, `zw = mullion_offset_and_width`
    pub catch_mullions: [f32; 4],
    /// `xyz = secondary_color_rgb`, `w = secondary_octabox_radius`
    pub catch_secondary_and_fade: [f32; 4],
    /// `xy = radial_uv_fade`, `zw = 0.0`
    pub catch_uv_fade_pad: [f32; 4],
}

/// Class 3: General-purpose wet multi-layer subsurface + moisture film material (64 bytes).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuWetSurfaceMaterial {
    pub base_color_rough: [f32; 4],
    pub secondary_color_rough: [f32; 4],
    pub sss_color_strength: [f32; 4],
    pub wetness_relief_cavity: [f32; 4],
}

/// Class 4: Anisotropic Marschner/Chiang cylindrical fibers & ribbons (48 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuFiberMaterial {
    pub hair_params: [f32; 4],
    pub hair_light_hint: [f32; 4],
    pub coverage_params: [f32; 4],
}

/// Class 5: Unlit gizmos, overlays & debug geometry (32 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuUnlitMaterial {
    pub color: [f32; 4],
    pub params: [f32; 4],
}

/// CPU-precomputed 3D tubular relief segment for [`GpuComposableTissueMaterial`] (112 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuTubularSegment {
    /// `xyz = p0`, `w = kind_code` (`TubularSegmentKind` `0..=7`)
    pub p0_kind: [f32; 4],
    /// `xyz = p1`, `w = ab_len` (`sqrt(dot(ab, ab))`)
    pub p1_len: [f32; 4],
    /// `xyz = ab` (`p1 - p0`, CPU-precomputed), `w = inv_len_sq` (`1.0 / dot(ab, ab)`, CPU-precomputed)
    pub ab_inv_len_sq: [f32; 4],
    /// `xyz = dir0`, `w = 0.0`
    pub dir0_pad: [f32; 4],
    /// `xyz = dir1`, `w = 0.0`
    pub dir1_pad: [f32; 4],
    pub radii_weights: [f32; 4],
    pub axial_bounds: [f32; 4],
}

/// Discrete localized pigmented/raised surface spot for [`GpuComposableTissueMaterial`] (64 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuLocalizedTissueSpot {
    /// `xyz = canonical reference_pos`, `w = radius_m`
    pub pos_radius: [f32; 4],
    /// `xyz = current surface normal` (0 to skip gate), `w = aspect_ratio`
    pub normal_aspect: [f32; 4],
    /// `x = pigment_density`, `y = pigment_warmth`, `z = elevation_m`, `w = border_softness`
    pub pigment_elev: [f32; 4],
    /// `x = angle_rad`, `y = irregularity`, `z = selected_highlight`, `w = shape_seed`
    pub shape_sel: [f32; 4],
}

/// Interactive 3D ellipsoidal region highlight for [`GpuComposableTissueMaterial`] (48 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuTissueRegionHighlight {
    /// `xyz = center_ref`, `w = active (0/1)`
    pub center_active: [f32; 4],
    /// `xyz = inv_half_extents (1/rx, 1/ry, 1/rz)`, `w = bilateral_mirror_x (0/1)`
    pub inv_extents_mirror: [f32; 4],
    /// `xyz = color_rgb`, `w = alpha`
    pub color_alpha: [f32; 4],
}

/// Class 6: Composable multi-layer biological tissue material with Beer-Lambert chromophores,
/// surface micro-relief, landmarks, CPU-precomputed scar segment, 20 CPU-precomputed 3D tubular
/// relief segments, interactive 3D region highlight, and 32 localized spots (4,720 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuComposableTissueMaterial {
    /// `xyz = origin_offset`, `w = effective_inv_scale` (CPU-precomputed)
    pub ref_origin_inv_scale: [f32; 4],
    /// `xy = axial_partition_band_y`, `z = bilateral_symmetry_x (0/1)`, `w = cranial_zone_shading (0/1)`
    pub ref_band_and_flags: [f32; 4],
    /// `xyz = primary_extinction_rgb`, `w = pigment_concentration`
    pub primary_ext_conc: [f32; 4],
    /// `xyz = secondary_extinction_rgb`, `w = pigment_warmth`
    pub secondary_ext_warmth: [f32; 4],
    /// `xyz = substrate_scatter_rgb`, `w = optical_depth_scale`
    pub substrate_and_opt_scale: [f32; 4],
    /// `xyz = perfusion_extinction_rgb`, `w = perfusion_density`
    pub perfusion_ext_density: [f32; 4],
    /// `xyz = venous_tint_rgb`, `w = perfusion_optical_scale`
    pub venous_tint_perf_scale: [f32; 4],
    /// `xyz = sss_scatter_rgb`, `w = sss_strength`
    pub sss_scatter_strength: [f32; 4],
    /// `xyz = thin_slab_extinction_rgb`, `w = thickness_scale`
    pub thin_slab_ext_thick: [f32; 4],
    /// `x = concentration_exponent`, `y = genetic_vascularity`, `z = under_cavity_venous`, `w = friction_pad_lightening`
    pub chromophore_extra: [f32; 4],
    /// `x = solar_macules`, `y = cellular_spots`, `z = sebum_coat`, `w = pore_relief`
    pub macules_and_coat: [f32; 4],
    /// `x = age_wrinkles`, `y = dynamic_strain_wrinkles`, `z = joint_keratin_roughness`, `w = keratin_plate_enabled (0/1)`
    pub wrinkles_and_keratin: [f32; 4],
    /// `x = mucosal_vermilion`, `y = mucosal_wetness`, `z = follicle_shadow`, `w = grazing_fuzz`
    pub mucosal_follicle_fuzz: [f32; 4],
    /// `x = canopy_root_shadow`, `yzw = canopy_root_rgb`
    pub canopy_root_shadow_rgb: [f32; 4],
    /// `x = canopy_penumbra`, `y = canopy_reach`, `z = master_stylize`, `w = planar_facets`
    pub canopy_and_stylize: [f32; 4],
    /// `xyz = radial_landmark_sym_pos`, `w = radial_landmark_enabled (0/1)`
    pub radial_landmark_pos_en: [f32; 4],
    /// `x = radial_landmark_pigment`, `y = radial_landmark_radius_m`, `zw = pit_landmark_yz`
    pub landmarks_params: [f32; 4],
    /// `xyz = scar_start`, `w = scar_intensity`
    pub scar_start_intensity: [f32; 4],
    /// `xyz = scar_end`, `w = blush_boost`
    pub scar_end_blush: [f32; 4],
    /// `xyz = scar_ab (scar_end - scar_start)` (CPU-precomputed), `w = scar_inv_len_sq` (`1 / dot(scar_ab.xy, scar_ab.xy)`)
    pub scar_ab_inv_len_sq: [f32; 4],
    /// `xyz = normalized light_dir_hint` (CPU-precomputed), `w = active_highlight_alpha`
    pub light_hint_highlight: [f32; 4],
    /// `x = trunk_visibility`, `y = relief_extrusion_m`, `z = hypertrophy_branching`, `w = caliber_tortuosity`
    pub tubular_params: [f32; 4],
    /// `x = tendon_definition`, `y = active_segment_count` (CPU-precomputed), `zw = 0.0`
    pub tubular_meta: [f32; 4],
    /// 20 CPU-precomputed tubular segments (`20 * 112 = 2,240` bytes).
    pub segments: [GpuTubularSegment; MAX_TUBULAR_SEGMENTS],
    /// `x = active_localized_spot_count`, `yzw = 0.0`
    pub spot_meta: [f32; 4],
    /// Interactive 3D region highlight (`48` bytes).
    pub region_highlight: GpuTissueRegionHighlight,
    /// 32 localized surface spots (`32 * 64 = 2,048` bytes).
    pub localized_spots: [GpuLocalizedTissueSpot; MAX_LOCALIZED_TISSUE_SPOTS],
}

impl Default for GpuComposableTissueMaterial {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Class 7: Anterior refractive optical chamber + bilateral fibrous iris/stroma + vascularized substrate
/// material (224 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuRefractiveChamberMaterial {
    /// `x = inv_ior` (CPU-precomputed), `y = fresnel_f0` (CPU-precomputed), `z = chamber_depth_m`, `w = dome_uv_radius`
    pub chamber_optics: [f32; 4],
    /// `x = dome_bulge`, `y = collarette_pos`, `z = aperture_closure`, `w = gaze_pitch_rad`
    pub dome_and_dynamics: [f32; 4],
    /// `xy = light_dir_xy`, `zw = 0.0`
    pub light_xy_pad: [f32; 4],
    pub pigment_ramp0: [f32; 4],
    pub pigment_ramp1: [f32; 4],
    pub pigment_ramp2: [f32; 4],
    pub pigment_ramp3: [f32; 4],
    pub substrate_base_pad: [f32; 4],
    pub substrate_vessel_pad: [f32; 4],
    /// `xyz = primary.stromal_tint_rgb`, `w = primary.pigment_concentration`
    pub primary_tint_conc: [f32; 4],
    /// `x = limbal_ring`, `y = substrate_vascularity`, `z = trabeculae_detail`, `w = aperture_dilation`
    pub primary_params: [f32; 4],
    /// `xyz = secondary.stromal_tint_rgb`, `w = secondary.pigment_concentration`
    pub secondary_tint_conc: [f32; 4],
    /// `x = limbal_ring`, `y = substrate_vascularity`, `z = trabeculae_detail`, `w = aperture_dilation`
    pub secondary_params: [f32; 4],
    /// `x = primary.iris_scale`, `y = secondary.iris_scale`, `z = primary.substrate_tint`, `w = secondary.substrate_tint`
    pub zone_scales_tints: [f32; 4],
}

/// Class 8: Multi-zone wet mineralized & mucosal cavity surface combining hard enamel/dentine elements,
/// stippled vascular mucosa with liquid meniscus, and dual-scale Voronoi papillae (272 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuMineralizedWetMaterial {
    /// `x = whiteness`, `y = wetness`, `z = master_stylize`, `w = cavity_aperture`
    pub oral_core: [f32; 4],
    /// `x = gloss`, `y = papillae_moisture`, `z = papillae_color`, `w = papillae_roughness`
    pub oral_detail: [f32; 4],
    /// `xyz = dentine_rgb`, `w = perikymata_freq`
    pub dentine_freq: [f32; 4],
    /// `xyz = enamel_rgb`, `w = embrasure_ao`
    pub enamel_ao: [f32; 4],
    /// `xyz = cervical_dentine_rgb`, `w = meniscus_roughness`
    pub cervical_dentine_meniscus: [f32; 4],
    pub incisal_opalescence_pad: [f32; 4],
    pub cervical_stain_pad: [f32; 4],
    pub selection_primary_pad: [f32; 4],
    pub selection_secondary_pad: [f32; 4],
    pub mucosa_base_pad: [f32; 4],
    pub mucosa_margin_pad: [f32; 4],
    pub mucosa_pigment_pad: [f32; 4],
    /// `xyz = papillae_light_rgb`, `w = papillae_freqs[0]`
    pub papillae_light_freq0: [f32; 4],
    /// `xyz = papillae_dark_rgb`, `w = papillae_freqs[1]`
    pub papillae_dark_freq1: [f32; 4],
    pub papillae_filiform_pad: [f32; 4],
    pub papillae_fungiform_pad: [f32; 4],
    pub cavity_deep_tint_pad: [f32; 4],
}

/// Compute params for `ibl_bake` (32 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct IblBakeParams {
    pub dims_mip_samples: [u32; 4],
    pub roughness_and_sss: [f32; 4],
}

/// Compute params for `cs_hiz_downsample` (16 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct HiZParams {
    pub src_dst_dims: [u32; 4],
}

/// Compute params for `cs_bloom_downsample` & `cs_bloom_upsample` (32 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct BloomParams {
    pub texel_threshold_knee: [f32; 4],
    pub radius_clamp_mip: [f32; 4],
}

/// Compute params for `cs_sss_separable` (32 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct SssSeparableParams {
    pub dir_and_inv_res: [f32; 4],
    pub profile_params: [f32; 4],
}

/// Compute params for `cs_taa` (32 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct TaaParams {
    pub inv_res_feedback_gamma: [f32; 4],
    pub disocc_params: [f32; 4],
}

/// Compute params for `cs_dof_coc` & `cs_dof_gather` (32 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct DofParams {
    pub lens_params: [f32; 4],
    pub inv_res_far: [f32; 4],
}

// ============================================================================
// Compile-time Size & Offset Assertions (exact 1:1 parity with shaders/common_shared.h)
// ============================================================================

const _: () = assert!(std::mem::size_of::<GpuBaseVertex>() == 80);
const _: () = assert!(std::mem::offset_of!(GpuBaseVertex, normal_pad) == 16);
const _: () = assert!(std::mem::offset_of!(GpuBaseVertex, tangent_w) == 32);
const _: () = assert!(std::mem::offset_of!(GpuBaseVertex, color0) == 48);
const _: () = assert!(std::mem::offset_of!(GpuBaseVertex, uv0) == 64);
const _: () = assert!(std::mem::offset_of!(GpuBaseVertex, uv1) == 72);

const _: () = assert!(std::mem::size_of::<GpuAuxVertex>() == 32);
const _: () = assert!(std::mem::offset_of!(GpuAuxVertex, attr1) == 16);

const _: () = assert!(std::mem::size_of::<FrameUniforms>() == 832);
const _: () = assert!(std::mem::offset_of!(FrameUniforms, camera_pos_fov) == 448);
const _: () = assert!(std::mem::offset_of!(FrameUniforms, sh_irradiance) == 544);
const _: () = assert!(
    std::mem::offset_of!(FrameUniforms, light_count_shadow_count_debug_mode_flags) == 688
);
const _: () = assert!(std::mem::offset_of!(FrameUniforms, post_params0) == 752);
const _: () = assert!(std::mem::offset_of!(FrameUniforms, post_flags_and_counts) == 816);

const _: () = assert!(std::mem::size_of::<PartUniforms>() == 224);
const _: () = assert!(std::mem::offset_of!(PartUniforms, normal_mat) == 128);
const _: () = assert!(std::mem::offset_of!(PartUniforms, material_index_flags) == 192);
const _: () = assert!(std::mem::offset_of!(PartUniforms, light_slice_and_ids) == 208);

const _: () = assert!(std::mem::size_of::<GpuLight>() == 80);
const _: () = assert!(std::mem::offset_of!(GpuLight, shadow_bias_normal_penumbra) == 64);

const _: () = assert!(std::mem::size_of::<GpuShadowCascade>() == 80);
const _: () = assert!(std::mem::size_of::<ShadowPassUniforms>() == 96);

const _: () = assert!(std::mem::size_of::<GpuStandardMaterial>() == 64);
const _: () = assert!(std::mem::size_of::<GpuLayeredSurfaceMaterial>() == 80);
const _: () = assert!(std::mem::size_of::<GpuDielectricShellMaterial>() == 192);
const _: () = assert!(std::mem::offset_of!(GpuDielectricShellMaterial, fresnel_and_opacity) == 32);
const _: () = assert!(
    std::mem::offset_of!(GpuDielectricShellMaterial, catch_key_dir_intensity) == 96
);
const _: () = assert!(std::mem::offset_of!(GpuDielectricShellMaterial, catch_uv_fade_pad) == 176);

const _: () = assert!(std::mem::size_of::<GpuWetSurfaceMaterial>() == 64);
const _: () = assert!(std::mem::size_of::<GpuFiberMaterial>() == 48);
const _: () = assert!(std::mem::size_of::<GpuUnlitMaterial>() == 32);

const _: () = assert!(std::mem::size_of::<GpuTubularSegment>() == 112);
const _: () = assert!(std::mem::offset_of!(GpuTubularSegment, ab_inv_len_sq) == 32);
const _: () = assert!(std::mem::offset_of!(GpuTubularSegment, axial_bounds) == 96);

const _: () = assert!(std::mem::size_of::<GpuLocalizedTissueSpot>() == 64);
const _: () = assert!(std::mem::size_of::<GpuTissueRegionHighlight>() == 48);
const _: () = assert!(std::mem::size_of::<GpuComposableTissueMaterial>() == 4720);
const _: () = assert!(std::mem::offset_of!(GpuComposableTissueMaterial, scar_ab_inv_len_sq) == 304);
const _: () = assert!(
    std::mem::offset_of!(GpuComposableTissueMaterial, light_hint_highlight) == 320
);
const _: () = assert!(std::mem::offset_of!(GpuComposableTissueMaterial, spot_meta) == 2608);
const _: () = assert!(std::mem::offset_of!(GpuComposableTissueMaterial, region_highlight) == 2624);
const _: () = assert!(std::mem::offset_of!(GpuComposableTissueMaterial, localized_spots) == 2672);
const _: () = assert!(std::mem::offset_of!(GpuComposableTissueMaterial, tubular_meta) == 352);
const _: () = assert!(std::mem::offset_of!(GpuComposableTissueMaterial, segments) == 368);

const _: () = assert!(std::mem::size_of::<GpuRefractiveChamberMaterial>() == 224);
const _: () = assert!(std::mem::offset_of!(GpuRefractiveChamberMaterial, pigment_ramp0) == 48);
const _: () = assert!(std::mem::offset_of!(GpuRefractiveChamberMaterial, primary_tint_conc) == 144);
const _: () = assert!(std::mem::offset_of!(GpuRefractiveChamberMaterial, zone_scales_tints) == 208);

const _: () = assert!(std::mem::size_of::<GpuMineralizedWetMaterial>() == 272);
const _: () = assert!(std::mem::offset_of!(GpuMineralizedWetMaterial, mucosa_base_pad) == 144);
const _: () = assert!(std::mem::offset_of!(GpuMineralizedWetMaterial, papillae_light_freq0) == 192);
const _: () = assert!(std::mem::offset_of!(GpuMineralizedWetMaterial, cavity_deep_tint_pad) == 256);

const _: () = assert!(std::mem::size_of::<IblBakeParams>() == 32);
const _: () = assert!(std::mem::size_of::<HiZParams>() == 16);
const _: () = assert!(std::mem::size_of::<BloomParams>() == 32);
const _: () = assert!(std::mem::size_of::<SssSeparableParams>() == 32);
const _: () = assert!(std::mem::size_of::<TaaParams>() == 32);
const _: () = assert!(std::mem::size_of::<DofParams>() == 32);
