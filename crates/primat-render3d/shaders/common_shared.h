// PRI'MAT 3D Renderer — Single-Source Shared ABI, Bindings & Math Utilities
// Coordinate conventions (identical on Metal and Vulkan with negative viewport height):
//   - Right-handed world space: +X right, +Y up, +Z front (camera looks down -Z in view space)
//   - NDC: x in [-1, 1], y in [-1, 1] (+Y up), z in [0, 1]
//   - Reversed-Z depth for both camera & shadow maps: near -> 1.0, far -> 0.0, compare GreaterEqual, clear 0.0
//   - Texture UV: (0, 0) top-left, (1, 1) bottom-right: uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)

#ifndef PRIMAT_RENDER3D_COMMON_SHARED_H
#define PRIMAT_RENDER3D_COMMON_SHARED_H

#include "shared_lang.h"

// ============================================================================
// Constants & Enumerations (matching src/abi.rs 1:1)
// ============================================================================

R3D_CONST float kPi     = 3.14159265358979323846f;
R3D_CONST float kTwoPi  = 6.28318530717958647692f;
R3D_CONST float kHalfPi = 1.57079632679489661923f;
R3D_CONST float kInvPi  = 0.31830988618379067154f;
R3D_CONST float kInv4Pi = 0.07957747154594766788f;

R3D_CONST uint kLightKindDirectional = 0u;
R3D_CONST uint kLightKindPoint       = 1u;
R3D_CONST uint kLightKindSpot        = 2u;

R3D_CONST uint kShadowTypePCF3x3     = 0u;
R3D_CONST uint kShadowTypePCSS       = 1u;

R3D_CONST uint kMatClassStandard          = 0u;
R3D_CONST uint kMatClassLayeredSurface    = 1u;
R3D_CONST uint kMatClassDielectricShell   = 2u;
R3D_CONST uint kMatClassWetSurface        = 3u;
R3D_CONST uint kMatClassFiber             = 4u;
R3D_CONST uint kMatClassUnlit             = 5u;
R3D_CONST uint kMatClassComposableTissue  = 6u;
R3D_CONST uint kMatClassRefractiveChamber = 7u;
R3D_CONST uint kMatClassMineralizedWet    = 8u;

R3D_CONST uint kShellModeRefractiveDome = 0u;
R3D_CONST uint kShellModeLiquidMeniscus = 1u;

R3D_CONST uint kTubularKindDisabled         = 0u;
R3D_CONST uint kTubularKindCylindricalVein  = 1u;
R3D_CONST uint kTubularKindPlanarArchVein   = 2u;
R3D_CONST uint kTubularKindGaussianSpotVein = 3u;
R3D_CONST uint kTubularKindLinearTendon     = 4u;
R3D_CONST uint kTubularKindAchillesTendon   = 5u;
R3D_CONST uint kTubularKindCervicalTendon   = 6u;
R3D_CONST uint kTubularKindClavicleRidge    = 7u;

R3D_CONST uint kDebugViewFinal             = 0u;
R3D_CONST uint kDebugViewAlbedo            = 1u;
R3D_CONST uint kDebugViewWorldNormal       = 2u;
R3D_CONST uint kDebugViewRoughness         = 3u;
R3D_CONST uint kDebugViewRoughnessMetallic = 3u;
R3D_CONST uint kDebugViewMetallic          = 4u;
R3D_CONST uint kDebugViewOverdraw          = 4u;
R3D_CONST uint kDebugViewAO                = 5u;
R3D_CONST uint kDebugViewDirectLight       = 6u;
R3D_CONST uint kDebugViewScreenVelocity    = 6u;
R3D_CONST uint kDebugViewIndirectIBL       = 7u;
R3D_CONST uint kDebugViewSsrConfidence     = 7u;
R3D_CONST uint kDebugViewShadow            = 8u;
R3D_CONST uint kDebugViewEmissiveSSS       = 9u;
R3D_CONST uint kDebugViewSubsurfaceMask    = 9u;
R3D_CONST uint kDebugViewFiberGeometry     = 10u;
R3D_CONST uint kDebugViewFiberFlatUnlit    = 11u;
R3D_CONST uint kDebugViewFiberCoverage     = 12u;
R3D_CONST uint kDebugViewFiberStrandId     = 13u;
R3D_CONST uint kDebugViewFiberDiffuse      = 14u;
R3D_CONST uint kDebugViewFiberSpecular     = 15u;
R3D_CONST uint kDebugViewFiberTransmission = 16u;
R3D_CONST uint kDebugViewLinearDepth       = 17u;
R3D_CONST uint kDebugViewWireframe         = 18u;
R3D_CONST uint kDebugViewPointCloud        = 19u;
R3D_CONST uint kDebugViewClay              = 20u;
R3D_CONST uint kDebugViewXRay              = 21u;

R3D_CONST uint kFrameFlagHasScreenAO       = 1u << 0;
R3D_CONST uint kFrameFlagHasContactShadows = 1u << 1;
R3D_CONST uint kFrameFlagHasSSR            = 1u << 2;
R3D_CONST uint kFrameFlagHasTAA            = 1u << 3;
R3D_CONST uint kFrameFlagHasBentNormals    = 1u << 4;
R3D_CONST uint kFrameFlagHasScreenSSS      = 1u << 5;
R3D_CONST uint kFrameFlagMSAA4x            = 1u << 6;
R3D_CONST uint kFrameFlagMSAAActive        = 1u << 7;

R3D_CONST uint kPartFlagMirroredWinding    = 1u << 0;
R3D_CONST uint kPartFlagReceiveSSR         = 1u << 1;
R3D_CONST uint kPartFlagScreenSSS          = 1u << 2;
R3D_CONST uint kPartFlagAlphaMasked        = 1u << 3;
R3D_CONST uint kPartFlagTransparent        = 1u << 4;
R3D_CONST uint kPartFlagAlphaToCoverage    = 1u << 5;
R3D_CONST uint kPartFlagIndexU16           = 1u << 6;

R3D_CONST uint kStdTexFlagAlbedo           = 1u << 0;
R3D_CONST uint kStdTexFlagNormal           = 1u << 1;
R3D_CONST uint kStdTexFlagORM              = 1u << 2;
R3D_CONST uint kStdTexFlagUseVertexColor   = 1u << 3;
R3D_CONST uint kStdTexFlagEmissive         = 1u << 4;

R3D_CONST uint kPostFlagSpatialAA          = 1u << 0;
R3D_CONST uint kPostFlagCAS                = 1u << 1;
R3D_CONST uint kPostFlagBloom              = 1u << 2;
R3D_CONST uint kPostFlagDoF                = 1u << 3;
R3D_CONST uint kPostFlagLuminanceScaling   = 1u << 4;
R3D_CONST uint kPostFlagGamutMapping       = 1u << 5;
R3D_CONST uint kPostFlagVignette           = 1u << 6;
R3D_CONST uint kPostFlagDither             = 1u << 7;
R3D_CONST uint kPostFlagPremultipliedOut   = 1u << 8;

R3D_CONST uint kToneMapperAgXPunchy        = 0u;
R3D_CONST uint kToneMapperAgXNeutral       = 1u;
R3D_CONST uint kToneMapperPBRNeutral       = 2u;
R3D_CONST uint kToneMapperGT7Uchimura      = 3u;
R3D_CONST uint kToneMapperACESFitted       = 4u;
R3D_CONST uint kToneMapperHejlFilmic       = 5u;

// ============================================================================
// Canonical Binding Indices (Metal)
// ============================================================================

#define R3D_VB_BASE             0
#define R3D_VB_AUX              1
#define R3D_VB_FRAME            2
#define R3D_VB_PART             3
#define R3D_VB_TISSUE_MATERIALS 4
#define R3D_VB_SHADOW_PASS      5
#define R3D_VB_PREV_BASE        5

#define R3D_FB_FRAME            0
#define R3D_FB_PART             1
#define R3D_FB_LIGHTS           2
#define R3D_FB_SHADOWS          3
#define R3D_FB_MATERIALS        4
#define R3D_FB_LIGHT_INDICES    5

#define R3D_FT_IBL_CUBE         0
#define R3D_FT_DFG_LUT          1
#define R3D_FT_SSS_LUT          2
#define R3D_FT_SHADOW_MAPS      3
#define R3D_FT_SCREEN_AO        4
#define R3D_FT_ALBEDO_TEX       5
#define R3D_FT_NORMAL_TEX       6
#define R3D_FT_ORM_TEX          7
#define R3D_FT_EMISSIVE_TEX     8

#define R3D_FS_LINEAR_CLAMP     0
#define R3D_FS_LINEAR_REPEAT    1
#define R3D_FS_SHADOW_CMP       2

// ============================================================================
// Shared Host <-> GPU POD Structs (16-byte aligned, matching src/abi.rs 1:1)
// ============================================================================

struct R3D_ALIGN16 GpuBaseVertex {
    float4 pos_pad;
    float4 normal_pad;
    float4 tangent_w;
    float4 color0;
    float2 uv0;
    float2 uv1;
};

struct R3D_ALIGN16 GpuAuxVertex {
    float4 attr0;
    float4 attr1;
};

struct R3D_ALIGN16 FrameUniforms {
    float4x4 view_proj;
    float4x4 unjittered_view_proj;
    float4x4 prev_view_proj;
    float4x4 inv_view_proj;
    float4x4 view_mat;
    float4x4 proj_mat;
    float4x4 inv_proj;
    float4   camera_pos_fov;
    float4   camera_near_far_aspect_focus;
    float4   viewport_size_inv;
    float4   jitter_prev_curr;
    float4   env_params;
    float4   skybox_color;
    float4   sh_irradiance[9];
    uint4    light_count_shadow_count_debug_mode_flags;
    float4   ao_ssr_params;
    float4   contact_ssr_params;
    float4   key_light_dir_shadow;
    float4   post_params0;
    float4   post_params1;
    float4   post_params2;
    float4   post_params3;
    uint4    post_flags_and_counts;
};

struct R3D_ALIGN16 PartUniforms {
    float4x4 world_mat;
    float4x4 prev_world_mat;
    float4x4 normal_mat;
    uint4    material_index_flags;
    uint4    light_slice_and_ids;
};

struct R3D_ALIGN16 GpuLight {
    float4 pos_or_dir_kind;
    float4 color_intensity;
    float4 spot_dir_range;
    float4 cones_shadow_idx;
    float4 shadow_bias_normal_penumbra;
};

struct R3D_ALIGN16 GpuShadowCascade {
    float4x4 light_view_proj;
    float4   texel_size_bias_type;
};

struct R3D_ALIGN16 ShadowPassUniforms {
    float4x4 light_view_proj;
    float4   light_dir_or_pos_ortho;
    float4   params;
};

struct R3D_ALIGN16 GpuStandardMaterial {
    float4 base_color;
    float4 surface_params;
    float4 emissive_color;
    float4 clearcoat_and_flags;
};

struct R3D_ALIGN16 GpuLayeredSurfaceMaterial {
    float4 base_color_rough;
    float4 sss_color_strength;
    float4 translucency_thickness_coat;
    float4 micro_relief_fuzz_pad;
    float4 secondary_color_rough;
};

struct R3D_ALIGN16 GpuDielectricShellMaterial {
    float4 highlight_dir_intensity;
    float4 optical_params;
    float4 fresnel_and_opacity;
    float4 tint_and_mode;
    float4 mucosal_params;
    float4 mucosal_shift_refl;
    float4 catch_key_dir_intensity;
    float4 catch_primary_geom;
    float4 catch_primary_color_sec_scale;
    float4 catch_mullions;
    float4 catch_secondary_and_fade;
    float4 catch_uv_fade_pad;
};

struct R3D_ALIGN16 GpuWetSurfaceMaterial {
    float4 base_color_rough;
    float4 secondary_color_rough;
    float4 sss_color_strength;
    float4 wetness_relief_cavity;
};

struct R3D_ALIGN16 GpuFiberMaterial {
    float4 hair_params;
    float4 hair_light_hint;
    float4 coverage_params;
};

struct R3D_ALIGN16 GpuUnlitMaterial {
    float4 color;
    float4 params;
};

struct R3D_ALIGN16 GpuTubularSegment {
    float4 p0_kind;
    float4 p1_len;
    float4 ab_inv_len_sq;
    float4 dir0_pad;
    float4 dir1_pad;
    float4 radii_weights;
    float4 axial_bounds;
};

struct R3D_ALIGN16 GpuLocalizedTissueSpot {
    float4 pos_radius;
    float4 normal_aspect;
    float4 pigment_elev;
    float4 shape_sel;
};

struct R3D_ALIGN16 GpuTissueRegionHighlight {
    float4 center_active;
    float4 inv_extents_mirror;
    float4 color_alpha;
};

struct R3D_ALIGN16 GpuComposableTissueMaterial {
    float4                   ref_origin_inv_scale;
    float4                   ref_band_and_flags;
    float4                   primary_ext_conc;
    float4                   secondary_ext_warmth;
    float4                   substrate_and_opt_scale;
    float4                   perfusion_ext_density;
    float4                   venous_tint_perf_scale;
    float4                   sss_scatter_strength;
    float4                   thin_slab_ext_thick;
    float4                   chromophore_extra;
    float4                   macules_and_coat;
    float4                   wrinkles_and_keratin;
    float4                   mucosal_follicle_fuzz;
    float4                   canopy_root_shadow_rgb;
    float4                   canopy_and_stylize;
    float4                   radial_landmark_pos_en;
    float4                   landmarks_params;
    float4                   scar_start_intensity;
    float4                   scar_end_blush;
    float4                   scar_ab_inv_len_sq;
    float4                   light_hint_highlight;
    float4                   tubular_params;
    float4                   tubular_meta;
    GpuTubularSegment        segments[20];
    float4                   spot_meta;
    GpuTissueRegionHighlight region_highlight;
    GpuLocalizedTissueSpot   localized_spots[32];
};

struct R3D_ALIGN16 GpuRefractiveChamberMaterial {
    float4 chamber_optics;
    float4 dome_and_dynamics;
    float4 light_xy_pad;
    float4 pigment_ramp0;
    float4 pigment_ramp1;
    float4 pigment_ramp2;
    float4 pigment_ramp3;
    float4 substrate_base_pad;
    float4 substrate_vessel_pad;
    float4 primary_tint_conc;
    float4 primary_params;
    float4 secondary_tint_conc;
    float4 secondary_params;
    float4 zone_scales_tints;
};

struct R3D_ALIGN16 GpuMineralizedWetMaterial {
    float4 oral_core;
    float4 oral_detail;
    float4 dentine_freq;
    float4 enamel_ao;
    float4 cervical_dentine_meniscus;
    float4 incisal_opalescence_pad;
    float4 cervical_stain_pad;
    float4 selection_primary_pad;
    float4 selection_secondary_pad;
    float4 mucosa_base_pad;
    float4 mucosa_margin_pad;
    float4 mucosa_pigment_pad;
    float4 papillae_light_freq0;
    float4 papillae_dark_freq1;
    float4 papillae_filiform_pad;
    float4 papillae_fungiform_pad;
    float4 cavity_deep_tint_pad;
};

struct R3D_ALIGN16 IblBakeParams {
    uint4  dims_mip_samples;
    float4 roughness_and_sss;
};

struct R3D_ALIGN16 HiZParams {
    uint4 src_dst_dims;
};

struct R3D_ALIGN16 BloomParams {
    float4 texel_threshold_knee;
    float4 radius_clamp_mip;
};

struct R3D_ALIGN16 SssSeparableParams {
    float4 dir_and_inv_res;
    float4 profile_params;
};

struct R3D_ALIGN16 TaaParams {
    float4 inv_res_feedback_gamma;
    float4 disocc_params;
};

struct R3D_ALIGN16 DofParams {
    float4 lens_params;
    float4 inv_res_far;
};

#ifdef R3D_IS_METAL
static_assert(sizeof(GpuBaseVertex) == 80, "GpuBaseVertex must be 80 bytes");
static_assert(sizeof(GpuAuxVertex) == 32, "GpuAuxVertex must be 32 bytes");
static_assert(sizeof(FrameUniforms) == 832, "FrameUniforms must be 832 bytes");
static_assert(sizeof(PartUniforms) == 224, "PartUniforms must be 224 bytes");
static_assert(sizeof(GpuLight) == 80, "GpuLight must be 80 bytes");
static_assert(sizeof(GpuShadowCascade) == 80, "GpuShadowCascade must be 80 bytes");
static_assert(sizeof(ShadowPassUniforms) == 96, "ShadowPassUniforms must be 96 bytes");
static_assert(sizeof(GpuStandardMaterial) == 64, "GpuStandardMaterial must be 64 bytes");
static_assert(sizeof(GpuLayeredSurfaceMaterial) == 80, "GpuLayeredSurfaceMaterial must be 80 bytes");
static_assert(sizeof(GpuDielectricShellMaterial) == 192, "GpuDielectricShellMaterial must be 192 bytes");
static_assert(sizeof(GpuWetSurfaceMaterial) == 64, "GpuWetSurfaceMaterial must be 64 bytes");
static_assert(sizeof(GpuFiberMaterial) == 48, "GpuFiberMaterial must be 48 bytes");
static_assert(sizeof(GpuUnlitMaterial) == 32, "GpuUnlitMaterial must be 32 bytes");
static_assert(sizeof(GpuTubularSegment) == 112, "GpuTubularSegment must be 112 bytes");
static_assert(sizeof(GpuLocalizedTissueSpot) == 64, "GpuLocalizedTissueSpot must be 64 bytes");
static_assert(sizeof(GpuTissueRegionHighlight) == 48, "GpuTissueRegionHighlight must be 48 bytes");
static_assert(sizeof(GpuComposableTissueMaterial) == 4720, "GpuComposableTissueMaterial must be 4720 bytes");
static_assert(R3D_OFFSETOF(GpuComposableTissueMaterial, segments) == 368, "GpuComposableTissueMaterial.segments offset");
static_assert(R3D_OFFSETOF(GpuComposableTissueMaterial, spot_meta) == 2608, "GpuComposableTissueMaterial.spot_meta offset");
static_assert(R3D_OFFSETOF(GpuComposableTissueMaterial, region_highlight) == 2624, "GpuComposableTissueMaterial.region_highlight offset");
static_assert(R3D_OFFSETOF(GpuComposableTissueMaterial, localized_spots) == 2672, "GpuComposableTissueMaterial.localized_spots offset");
static_assert(sizeof(GpuRefractiveChamberMaterial) == 224, "GpuRefractiveChamberMaterial must be 224 bytes");
static_assert(sizeof(GpuMineralizedWetMaterial) == 272, "GpuMineralizedWetMaterial must be 272 bytes");
static_assert(sizeof(IblBakeParams) == 32, "IblBakeParams must be 32 bytes");
static_assert(sizeof(HiZParams) == 16, "HiZParams must be 16 bytes");
static_assert(sizeof(BloomParams) == 32, "BloomParams must be 32 bytes");
static_assert(sizeof(SssSeparableParams) == 32, "SssSeparableParams must be 32 bytes");
static_assert(sizeof(TaaParams) == 32, "TaaParams must be 32 bytes");
static_assert(sizeof(DofParams) == 32, "DofParams must be 32 bytes");
#endif

// ============================================================================
// Safe Math, Basis, Coordinate & Color Utilities
// ============================================================================

R3D_INLINE float3 safe_norm3(float3 v, float3 fallback) {
    float l2 = dot(v, v);
    return (l2 > 1e-12f) ? (v * r3d_rsqrt(l2)) : fallback;
}

R3D_INLINE float3 safe_norm3_default(float3 v) {
    return safe_norm3(v, float3(0.0f, 0.0f, 1.0f));
}

R3D_INLINE float2 safe_norm2(float2 v, float2 fallback) {
    float l2 = dot(v, v);
    return (l2 > 1e-10f) ? (v * r3d_rsqrt(l2)) : fallback;
}

/// Duff et al. (2017) branchless orthonormal tangent frame from a unit normal.
R3D_INLINE void build_orthonormal_basis(float3 n, R3D_OUT(float3, out_t), R3D_OUT(float3, out_b)) {
    float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float b = n.x * n.y * a;
    out_t = float3(1.0f + s * n.x * n.x * a, s * b, -s * n.x);
    out_b = float3(b, s + n.y * n.y * a, -n.y);
}

R3D_INLINE float3 rotate_y(float3 d, float yaw) {
    if (abs(yaw) < 1e-6f) {
        return d;
    }
    float c = cos(yaw);
    float s = sin(yaw);
    return float3(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
}

R3D_INLINE float2 ndc_to_uv(float2 ndc) {
    return float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
}

R3D_INLINE float2 uv_to_ndc(float2 uv) {
    return float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
}

R3D_INLINE bool is_ortho_projection(R3D_CREF(FrameUniforms) frame) {
    return frame.proj_mat[3][3] > 0.5f;
}

R3D_INLINE float3 camera_view_dir_world(R3D_CREF(FrameUniforms) frame, float3 world_pos) {
    if (is_ortho_projection(frame)) {
        return safe_norm3(
            float3(frame.view_mat[0][2], frame.view_mat[1][2], frame.view_mat[2][2]),
            float3(0.0f, 0.0f, 1.0f)
        );
    }
    return safe_norm3(frame.camera_pos_fov.xyz - world_pos, float3(0.0f, 0.0f, 1.0f));
}

R3D_INLINE float3 reconstruct_view_pos(float2 uv, float depth_ndc, R3D_CREF(FrameUniforms) frame) {
    float4 clip = float4(uv_to_ndc(uv), depth_ndc, 1.0f);
    float4 view_p = frame.inv_proj * clip;
    return view_p.xyz / max(abs(view_p.w), 1e-7f) * (view_p.w < 0.0f ? -1.0f : 1.0f);
}

R3D_INLINE float ndc_depth_to_linear_z(float2 uv, float depth_ndc, R3D_CREF(FrameUniforms) frame) {
    if (depth_ndc <= 1e-7f) {
        return frame.camera_near_far_aspect_focus.y;
    }
    float3 vp = reconstruct_view_pos(uv, depth_ndc, frame);
    return max(-vp.z, 1e-4f);
}

R3D_INLINE float3 reconstruct_world_pos(float2 uv, float depth_ndc, R3D_CREF(FrameUniforms) frame) {
    float4 clip = float4(uv_to_ndc(uv), depth_ndc, 1.0f);
    float4 world = frame.inv_view_proj * clip;
    return world.xyz / max(abs(world.w), 1e-7f) * (world.w < 0.0f ? -1.0f : 1.0f);
}

R3D_INLINE float linear_to_srgb_ch(float x) {
    float c = max(x, 0.0f);
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * pow(c, 1.0f / 2.4f) - 0.055f);
}

R3D_INLINE float3 linear_to_srgb(float3 lin) {
    return float3(linear_to_srgb_ch(lin.x), linear_to_srgb_ch(lin.y), linear_to_srgb_ch(lin.z));
}

R3D_INLINE float srgb_to_linear_ch(float x) {
    float c = max(x, 0.0f);
    return (c <= 0.04045f) ? (c / 12.92f) : pow((c + 0.055f) / 1.055f, 2.4f);
}

R3D_INLINE float3 srgb_to_linear(float3 srgb) {
    return float3(srgb_to_linear_ch(srgb.x), srgb_to_linear_ch(srgb.y), srgb_to_linear_ch(srgb.z));
}

R3D_INLINE float luminance_rec709(float3 rgb) {
    return dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
}

R3D_INLINE float3 rgb_to_ycocg(float3 rgb) {
    float y  =  0.25f * rgb.r + 0.5f * rgb.g + 0.25f * rgb.b;
    float co =  0.5f  * rgb.r                - 0.5f  * rgb.b;
    float cg = -0.25f * rgb.r + 0.5f * rgb.g - 0.25f * rgb.b;
    return float3(y, co, cg);
}

R3D_INLINE float3 ycocg_to_rgb(float3 ycocg) {
    float tmp = ycocg.x - ycocg.z;
    float r = tmp + ycocg.y;
    float g = ycocg.x + ycocg.z;
    float b = tmp - ycocg.y;
    return float3(r, g, b);
}

R3D_INLINE float halton_base(uint index, uint base) {
    float f = 1.0f;
    float r = 0.0f;
    uint i = index;
    while (i > 0u) {
        f /= float(base);
        r += f * float(i % base);
        i /= base;
    }
    return r;
}

R3D_INLINE float2 halton_23(uint index) {
    return float2(halton_base(index + 1u, 2u), halton_base(index + 1u, 3u));
}

R3D_INLINE float2 vogel_disk_sample(uint sample_idx, uint sample_count, float phi_offset) {
    R3D_CONSTEXPR float kGoldenAngle = 2.39996322972865332f;
    float r = sqrt((float(sample_idx) + 0.5f) / float(max(sample_count, 1u)));
    float theta = float(sample_idx) * kGoldenAngle + phi_offset;
    return float2(cos(theta), sin(theta)) * r;
}

R3D_INLINE float interleaved_gradient_noise(float2 pixel_pos, float frame_index) {
    float2 p = pixel_pos + float2(5.588238f * r3d_fmod(frame_index, 64.0f));
    return fract(52.9829189f * fract(dot(p, float2(0.06711056f, 0.00583715f))));
}

R3D_INLINE float3 eval_linear_depth_vis(R3D_CREF(FrameUniforms) frame, float3 world_pos) {
    float view_z = (frame.view_mat * float4(world_pos, 1.0f)).z;
    float lin_depth = abs(view_z);
    float d_vis = clamp(1.0f / (1.0f + lin_depth * 2.2f), 0.0f, 1.0f);
    float band_5mm  = smoothstep(0.42f, 0.50f, abs(fract(lin_depth * 200.0f) - 0.5f));
    float band_20mm = smoothstep(0.45f, 0.50f, abs(fract(lin_depth * 50.0f) - 0.5f));
    float contour = 1.0f - band_5mm * 0.12f - band_20mm * 0.18f;
    float3 ramp = mix(
        mix(float3(0.03f, 0.08f, 0.18f), float3(0.14f, 0.52f, 0.68f), smoothstep(0.05f, 0.45f, d_vis)),
        float3(0.96f, 0.98f, 1.00f),
        smoothstep(0.42f, 0.92f, d_vis)
    );
    return clamp(ramp * contour, float3(0.0f), float3(1.0f));
}

/// Mikkelsen (2010) screen-space surface-gradient bump perturbation clamped in tangent space.
R3D_INLINE float3 perturb_normal_surface_gradient(
    float3   world_pos,
    float3x3 tbn,
    float    height_field,
    float    bump_scale
) {
    float3 smooth_n = tbn[2];
    float3 dpdx_pos = r3d_dfdx(world_pos);
    float3 dpdy_pos = r3d_dfdy(world_pos);
    float dhdx = r3d_dfdx(height_field);
    float dhdy = r3d_dfdy(height_field);
    float3 c1 = cross(dpdy_pos, smooth_n);
    float3 c2 = cross(smooth_n, dpdx_pos);
    float3 g1 = (dot(c1, c1) > 1e-12f) ? (c1 * r3d_rsqrt(dot(c1, c1))) : float3(0.0f);
    float3 g2 = (dot(c2, c2) > 1e-12f) ? (c2 * r3d_rsqrt(dot(c2, c2))) : float3(0.0f);
    float3 surf_grad = g1 * dhdx + g2 * dhdy;
    float3 raw_micro = smooth_n + surf_grad * (bump_scale / max(length(dpdx_pos) + length(dpdy_pos), 1e-5f));
    float3 world_micro = safe_norm3(raw_micro, smooth_n);
    float3 local_n = transpose(tbn) * world_micro;
    local_n.z = max(local_n.z, 0.15f);
    return safe_norm3(tbn * safe_norm3_default(local_n), smooth_n);
}

struct ScreenAuxSample {
    float  screen_ao;
    float  contact_shadow;
    float3 diffuse_normal;
};

R3D_INLINE ScreenAuxSample sample_screen_aux(
    R3D_CREF(FrameUniforms)  frame,
    R3D_TEX2D_PARAM(screen_ao_tex),
    R3D_SAMPLER_PARAM(linear_clamp),
    float2                   frag_xy,
    float3                   macro_n
) {
    ScreenAuxSample res;
    res.screen_ao = 1.0f;
    res.contact_shadow = 1.0f;
    res.diffuse_normal = macro_n;

    uint flags = frame.light_count_shadow_count_debug_mode_flags.w;
    if ((flags & (kFrameFlagHasScreenAO | kFrameFlagHasContactShadows | kFrameFlagHasBentNormals)) != 0u) {
        float2 uv = frag_xy * frame.viewport_size_inv.zw;
        float4 aux = R3D_SAMPLE_2D(screen_ao_tex, linear_clamp, uv);
        if ((flags & kFrameFlagHasScreenAO) != 0u) {
            res.screen_ao = clamp(aux.r, 0.0f, 1.0f);
        }
        if ((flags & kFrameFlagHasContactShadows) != 0u) {
            res.contact_shadow = clamp(aux.g, 0.0f, 1.0f);
        }
        if ((flags & kFrameFlagHasBentNormals) != 0u) {
            float2 bn_xy = aux.ba * 2.0f - 1.0f;
            float3 T;
            float3 B;
            build_orthonormal_basis(macro_n, T, B);
            res.diffuse_normal = safe_norm3(macro_n + T * (bn_xy.x * 0.45f) + B * (bn_xy.y * 0.45f), macro_n);
        }
    }
    return res;
}

R3D_INLINE float3x3 reconstruct_tbn_vectors(
    float3 world_normal,
    float3 world_tangent,
    float3 world_bitangent,
    bool   is_front_face
) {
    float3 N = safe_norm3(world_normal, float3(0.0f, 0.0f, 1.0f));
    if (!is_front_face) {
        N = -N;
    }
    float3 T = world_tangent - N * dot(N, world_tangent);
    float tl2 = dot(T, T);
    float3 B;
    if (tl2 > 1e-10f) {
        T *= r3d_rsqrt(tl2);
        B = safe_norm3(world_bitangent - N * dot(N, world_bitangent) - T * dot(T, world_bitangent), cross(N, T));
    } else {
        build_orthonormal_basis(N, T, B);
    }
    return float3x3(T, B, N);
}

#endif // PRIMAT_RENDER3D_COMMON_SHARED_H
