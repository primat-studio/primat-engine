// PRI'MAT 3D Renderer — Single-Source PBR BRDF, Photometric Lighting, IBL & Shadow Library
// Shared 1:1 between Metal 3.1 and Vulkan 1.4.

#ifndef PRIMAT_RENDER3D_BRDF_SHARED_H
#define PRIMAT_RENDER3D_BRDF_SHARED_H

#include "common_shared.h"

// ============================================================================
// Camera Photometric Exposure (1:1 Filament Exposure.cpp)
// ============================================================================

R3D_INLINE float compute_ev100(float aperture, float shutter_speed, float sensitivity) {
    return log2((aperture * aperture) / max(shutter_speed, 1e-6f) * (100.0f / max(sensitivity, 1.0f)));
}

R3D_INLINE float compute_pre_exposure(float ev100) {
    return 1.0f / (1.2f * exp2(ev100));
}

// ============================================================================
// Microfacet GGX BRDF Primitives & Energy Compensation
// ============================================================================

R3D_INLINE float perceptual_to_alpha(float perceptual_roughness) {
    float r = clamp(perceptual_roughness, 0.05f, 1.0f);
    return max(r * r, 0.0025f);
}

R3D_INLINE float compute_dielectric_f0(float reflectance) {
    float r = clamp(reflectance, 0.0f, 1.0f);
    return 0.16f * r * r;
}

R3D_INLINE float compute_ior_f0(float ior) {
    float k = (ior - 1.0f) / max(ior + 1.0f, 1e-4f);
    return k * k;
}

R3D_INLINE float D_GGX(float NoH, float alpha) {
    float one_minus_noh2 = max(1.0f - NoH * NoH, 0.0f);
    float a = NoH * alpha;
    float k = alpha / max(one_minus_noh2 + a * a, 1e-7f);
    return (k * k) * kInvPi;
}

R3D_INLINE float V_SmithGGXCorrelated(float NoV, float NoL, float alpha) {
    float a2 = alpha * alpha;
    float lambda_v = NoL * sqrt(max((NoV - a2 * NoV) * NoV + a2, 1e-7f));
    float lambda_l = NoV * sqrt(max((NoL - a2 * NoL) * NoL + a2, 1e-7f));
    return 0.5f / max(lambda_v + lambda_l, 1e-6f);
}

R3D_INLINE float V_Kelemen(float LoH) {
    return 0.25f / max(LoH * LoH, 1e-5f);
}

R3D_INLINE float D_GGX_Anisotropic(float at, float ab, float ToH, float BoH, float NoH) {
    float a2 = at * ab;
    float3 d = float3(ab * ToH, at * BoH, a2 * NoH);
    float d2 = max(dot(d, d), 1e-7f);
    float b2 = a2 / d2;
    return a2 * b2 * b2 * kInvPi;
}

R3D_INLINE float V_SmithGGXCorrelated_Anisotropic(
    float at, float ab,
    float ToV, float BoV,
    float ToL, float BoL,
    float NoV, float NoL
) {
    float lambda_v = NoL * length(float3(at * ToV, ab * BoV, NoV));
    float lambda_l = NoV * length(float3(at * ToL, ab * BoL, NoL));
    return 0.5f / max(lambda_v + lambda_l, 1e-6f);
}

R3D_INLINE float3 F_Schlick(float u, float3 f0, float f90) {
    float m = clamp(1.0f - u, 0.0f, 1.0f);
    float m2 = m * m;
    float m5 = m2 * m2 * m;
    return f0 + (float3(f90) - f0) * m5;
}

R3D_INLINE float F_Schlick_scalar(float u, float f0, float f90) {
    float m = clamp(1.0f - u, 0.0f, 1.0f);
    float m2 = m * m;
    float m5 = m2 * m2 * m;
    return f0 + (f90 - f0) * m5;
}

R3D_INLINE float3 F_SchlickRoughness(float NoV, float3 f0, float roughness) {
    float m = clamp(1.0f - NoV, 0.0f, 1.0f);
    float m2 = m * m;
    float m5 = m2 * m2 * m;
    return f0 + (max(float3(1.0f - roughness), f0) - f0) * m5;
}

R3D_INLINE float3 compute_energy_compensation(float3 f0, float2 dfg) {
    return 1.0f + f0 * (1.0f / max(dfg.y, 1e-4f) - 1.0f);
}

R3D_INLINE float compute_specular_occlusion(float NoV, float ao, float roughness) {
    return clamp(pow(max(NoV + ao, 1e-4f), exp2(-16.0f * roughness - 1.0f)) - 1.0f + ao, 0.0f, 1.0f);
}

R3D_INLINE float apply_specular_aa(float perceptual_roughness, float3 geometric_normal) {
    float3 dndu = r3d_dfdx(geometric_normal);
    float3 dndv = r3d_dfdy(geometric_normal);
    float variance = 0.20f * (dot(dndu, dndu) + dot(dndv, dndv));
    float kernel_roughness2 = min(2.0f * variance, 0.18f);
    float r2 = perceptual_roughness * perceptual_roughness;
    return clamp(sqrt(clamp(r2 + kernel_roughness2, 0.0025f, 1.0f)), 0.05f, 1.0f);
}

// ============================================================================
// Direct Photometric Light Evaluation (Directional lux, Point/Spot lumens)
// ============================================================================

struct LightSample {
    float3 L;
    float3 illuminance;
    float  attenuation;
    int    shadow_idx;
};

R3D_INLINE float smooth_distance_attenuation(float dist_sq, float falloff_radius) {
    float inv_r2 = 1.0f / max(falloff_radius * falloff_radius, 1e-4f);
    float factor = dist_sq * inv_r2;
    float smooth_f = clamp(1.0f - factor * factor, 0.0f, 1.0f);
    return (smooth_f * smooth_f) / max(dist_sq, 1e-4f);
}

R3D_INLINE float spot_cone_attenuation(float cos_theta, float cos_inner, float cos_outer) {
    return smoothstep(cos_outer, max(cos_inner, cos_outer + 1e-4f), cos_theta);
}

R3D_INLINE float spot_effective_solid_angle(float cos_inner, float cos_outer) {
    return max(kPi * (2.0f - cos_inner - cos_outer), 1e-4f);
}

R3D_INLINE LightSample evaluate_light(GpuLight light, float3 world_pos, float pre_exposure) {
    LightSample s;
    uint kind = uint(light.pos_or_dir_kind.w + 0.5f);
    s.shadow_idx = (light.cones_shadow_idx.z >= -0.25f) ? int(light.cones_shadow_idx.z + 0.5f) : -1;

    if (kind == kLightKindDirectional) {
        s.L = safe_norm3(-light.pos_or_dir_kind.xyz, float3(0.0f, 1.0f, 0.0f));
        s.attenuation = 1.0f;
        s.illuminance = light.color_intensity.rgb * max(light.color_intensity.w, 0.0f) * pre_exposure;
    } else {
        float3 to_light = light.pos_or_dir_kind.xyz - world_pos;
        float dist_sq = dot(to_light, to_light);
        float inv_dist = r3d_rsqrt(max(dist_sq, 1e-8f));
        s.L = to_light * inv_dist;
        float dist_atten = smooth_distance_attenuation(dist_sq, max(light.spot_dir_range.w, 0.1f));

        if (kind == kLightKindPoint) {
            float candela = max(light.color_intensity.w, 0.0f) * kInv4Pi;
            s.attenuation = dist_atten;
            s.illuminance = light.color_intensity.rgb * (candela * dist_atten * pre_exposure);
        } else {
            float3 spot_travel = safe_norm3(light.spot_dir_range.xyz, float3(0.0f, -1.0f, 0.0f));
            float cos_theta = dot(-s.L, spot_travel);
            float cos_inner = light.cones_shadow_idx.x;
            float cos_outer = light.cones_shadow_idx.y;
            float cone_atten = spot_cone_attenuation(cos_theta, cos_inner, cos_outer);
            float candela = max(light.color_intensity.w, 0.0f) / spot_effective_solid_angle(cos_inner, cos_outer);
            s.attenuation = dist_atten * cone_atten;
            s.illuminance = light.color_intensity.rgb * (candela * s.attenuation * pre_exposure);
        }
    }
    return s;
}

// ============================================================================
// Direct Surface PBR Evaluation (Cook-Torrance GGX + Multi-Scatter + Clearcoat)
// ============================================================================

struct SurfaceShadingResult {
    float3 diffuse;
    float3 specular;
};

R3D_INLINE SurfaceShadingResult evaluate_direct_pbr(
    float3 N,
    float3 V,
    float3 L,
    float3 base_albedo,
    float3 f0,
    float  metallic,
    float  perceptual_roughness,
    float3 energy_comp,
    float  clearcoat,
    float  clearcoat_roughness,
    float3 illuminance
) {
    SurfaceShadingResult res;
    res.diffuse = float3(0.0f);
    res.specular = float3(0.0f);

    float NoL = dot(N, L);
    if (NoL <= 1e-5f) {
        return res;
    }

    float NoV = max(dot(N, V), 1e-4f);
    float3 H = safe_norm3(V + L, N);
    float NoH = clamp(dot(N, H), 0.0f, 1.0f);
    float LoH = clamp(dot(L, H), 0.0f, 1.0f);

    float alpha = perceptual_to_alpha(perceptual_roughness);
    float D = D_GGX(NoH, alpha);
    float Vis = V_SmithGGXCorrelated(NoV, NoL, alpha);
    float3 F = F_Schlick(LoH, f0, 1.0f);

    float3 Fr = (D * Vis) * F * energy_comp;
    float3 kD = (float3(1.0f) - F) * (1.0f - metallic);
    float3 Fd = base_albedo * kD * kInvPi;

    float3 coat_spec = float3(0.0f);
    float coat_atten = 1.0f;
    if (kSpecHasClearcoat && clearcoat > 1e-3f) {
        float cc_alpha = perceptual_to_alpha(clearcoat_roughness);
        float Dc = D_GGX(NoH, cc_alpha);
        float Vc = V_Kelemen(LoH);
        float Fc = F_Schlick_scalar(LoH, 0.04f, 1.0f) * clearcoat;
        coat_spec = float3(Dc * Vc * Fc);
        coat_atten = 1.0f - Fc;
    }

    float3 rad = illuminance * NoL;
    res.diffuse = (Fd * coat_atten) * rad;
    res.specular = (Fr * coat_atten + coat_spec) * rad;
    return res;
}

R3D_INLINE float3 evaluate_subsurface_lobe(
    float3 N,
    float3 V,
    float3 L,
    float  thickness,
    float  subsurface_power,
    float3 subsurface_color,
    float3 illuminance
) {
    float NoL = dot(N, L);
    float scatter_voh = clamp(dot(V, -L), 0.0f, 1.0f);
    float forward_scatter = exp2(scatter_voh * subsurface_power - subsurface_power) * smoothstep(0.25f, -0.35f, NoL);
    float wrap_back = clamp((-NoL + 0.20f) * (1.0f - thickness), 0.0f, 1.0f) * smoothstep(0.30f, -0.10f, NoL) * 0.45f;
    float subsurface = clamp(wrap_back + forward_scatter * (1.0f - thickness), 0.0f, 1.0f);
    return (subsurface_color * (subsurface * kInvPi)) * illuminance;
}

// ============================================================================
// IBL Evaluation: 3-Band SH Diffuse Irradiance + Prefiltered GGX Specular
// ============================================================================

R3D_INLINE float3 eval_sh_diffuse_irradiance(R3D_CREF(FrameUniforms) frame, float3 world_n, float env_yaw) {
    float3 n = rotate_y(safe_norm3(world_n, float3(0.0f, 1.0f, 0.0f)), -env_yaw);
    float3 irrad =
        frame.sh_irradiance[0].rgb *  0.282095f +
        frame.sh_irradiance[1].rgb * (-0.325735f * n.y) +
        frame.sh_irradiance[2].rgb * ( 0.325735f * n.z) +
        frame.sh_irradiance[3].rgb * (-0.325735f * n.x) +
        frame.sh_irradiance[4].rgb * ( 0.273137f * n.x * n.y) +
        frame.sh_irradiance[5].rgb * (-0.273137f * n.y * n.z) +
        frame.sh_irradiance[6].rgb * ( 0.078848f * (3.0f * n.z * n.z - 1.0f)) +
        frame.sh_irradiance[7].rgb * (-0.273137f * n.x * n.z) +
        frame.sh_irradiance[8].rgb * ( 0.136569f * (n.x * n.x - n.y * n.y));
    return max(irrad, float3(0.0f));
}

struct IblResult {
    float3 diffuse;
    float3 specular;
};

R3D_INLINE IblResult evaluate_ibl(
    R3D_CREF(FrameUniforms)   frame,
    R3D_TEXCUBE_PARAM(ibl_cube),
    R3D_TEX2D_PARAM(dfg_lut),
    R3D_SAMPLER_PARAM(linear_clamp),
    float3                    N,
    float3                    V,
    float3                    diffuse_normal,
    float3                    base_albedo,
    float3                    f0,
    float                     metallic,
    float                     perceptual_roughness,
    float                     diffuse_ao,
    float                     clearcoat,
    float                     clearcoat_roughness,
    R3D_OUT(float2, out_dfg),
    R3D_OUT(float3, out_energy_comp)
) {
    float NoV = clamp(dot(N, V), 1e-4f, 1.0f);
    float r = clamp(perceptual_roughness, 0.05f, 1.0f);

    float2 dfg = R3D_SAMPLE_2D(dfg_lut, linear_clamp, float2(NoV, r)).rg;
    out_dfg = dfg;
    float3 energy_comp = compute_energy_compensation(f0, dfg);
    out_energy_comp = energy_comp;

    float env_yaw = frame.env_params.y;
    float ibl_scale = frame.env_params.x * frame.env_params.z;
    float max_mip = float(max(frame.post_flags_and_counts.y, 1u) - 1u);

    float3 sh_irrad = eval_sh_diffuse_irradiance(frame, diffuse_normal, env_yaw);

    float3 R = reflect(-V, N);
    float3 R_dom = safe_norm3(mix(R, N, r * r * 0.25f), N);
    float3 R_env = rotate_y(R_dom, -env_yaw);
    float lod = r * max_mip;
    float3 prefiltered = R3D_SAMPLE_CUBE_LOD(ibl_cube, linear_clamp, R_env, lod).rgb;

    float3 FssEss = mix(float3(dfg.x), float3(dfg.y), f0);
    float3 F_spec = FssEss * energy_comp;
    float3 kD = max(float3(1.0f) - F_spec, float3(0.0f)) * (1.0f - metallic);

    float spec_ao = compute_specular_occlusion(NoV, diffuse_ao, r);

    float3 ibl_diff = base_albedo * kD * sh_irrad * (diffuse_ao * ibl_scale);
    float3 ibl_spec = prefiltered * F_spec * (spec_ao * ibl_scale);

    if (kSpecHasClearcoat && clearcoat > 1e-3f) {
        float cc_r = clamp(clearcoat_roughness, 0.04f, 1.0f);
        float Fc = F_Schlick_scalar(NoV, 0.04f, 1.0f) * clearcoat;
        float3 R_cc = rotate_y(R, -env_yaw);
        float3 cc_pref = R3D_SAMPLE_CUBE_LOD(ibl_cube, linear_clamp, R_cc, cc_r * max_mip).rgb;
        float cc_ao = compute_specular_occlusion(NoV, diffuse_ao, cc_r);
        float coat_atten = 1.0f - Fc;
        ibl_diff *= coat_atten;
        ibl_spec = ibl_spec * coat_atten + cc_pref * (Fc * cc_ao * ibl_scale);
    }

    IblResult res;
    res.diffuse = ibl_diff;
    res.specular = ibl_spec;
    return res;
}

// ============================================================================
// Reversed-Z Hardware Shadow Filtering (3x3 PCF & 8-Blocker / 16-Tap PCSS)
// ============================================================================

R3D_INLINE float sample_shadow_pcf3x3(
    R3D_SHADOW_ARRAY_PARAM(shadow_maps),
    R3D_SHADOW_SAMPLER_PARAM(shadow_cmp),
    float2 uv,
    uint   slice,
    float  z_ref,
    float  texel_size,
    float2 frag_xy
) {
    float phi = interleaved_gradient_noise(frag_xy, 0.0f) * kTwoPi;
    float radius = texel_size * 1.55f;
    float vis = R3D_SAMPLE_SHADOW_CMP(shadow_maps, shadow_cmp, uv, slice, z_ref);
    for (uint i = 0u; i < 8u; ++i) {
        float2 offs = vogel_disk_sample(i, 8u, phi) * radius;
        float2 suv = clamp(uv + offs, float2(0.001f), float2(0.999f));
        vis += R3D_SAMPLE_SHADOW_CMP(shadow_maps, shadow_cmp, suv, slice, z_ref);
    }
    return vis * (1.0f / 9.0f);
}

R3D_INLINE float sample_shadow_pcss(
    R3D_SHADOW_ARRAY_PARAM(shadow_maps),
    R3D_SAMPLER_PARAM(linear_clamp),
    R3D_SHADOW_SAMPLER_PARAM(shadow_cmp),
    float2 uv,
    uint   slice,
    float  z_ref,
    float  texel_size,
    float  penumbra_scale,
    float2 frag_xy,
    float  frame_index
) {
    float phi = interleaved_gradient_noise(frag_xy, frame_index) * kTwoPi;
    float res_scale = clamp((1.0f / 2048.0f) / max(texel_size, 1e-6f), 0.5f, 2.5f);

    float search_radius = texel_size * clamp(penumbra_scale * 8.5f * res_scale, 2.5f, 28.0f);
    float blocker_delta_sum = 0.0f;
    float blocker_count = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        float2 offs = vogel_disk_sample(i, 8u, phi) * search_radius;
        float2 suv = clamp(uv + offs, float2(0.001f), float2(0.999f));
        float d_occ = R3D_SAMPLE_SHADOW_RAW(shadow_maps, linear_clamp, suv, slice);
        if (d_occ > z_ref) {
            blocker_delta_sum += (d_occ - z_ref);
            blocker_count += 1.0f;
        }
    }
    if (blocker_count < 0.5f) {
        return 1.0f;
    }

    float depth_delta = max(blocker_delta_sum / blocker_count, 0.0f);
    float penumbra_texels = clamp((1.4f + depth_delta * 200.0f * penumbra_scale) * res_scale, 1.4f * res_scale, 24.0f);
    float filter_radius = penumbra_texels * texel_size;

    float vis = 0.0f;
    for (uint i = 0u; i < 16u; ++i) {
        float2 offs = vogel_disk_sample(i, 16u, phi + 0.6180339f * kTwoPi) * filter_radius;
        float2 suv = clamp(uv + offs, float2(0.001f), float2(0.999f));
        vis += R3D_SAMPLE_SHADOW_CMP(shadow_maps, shadow_cmp, suv, slice, z_ref);
    }
    return vis * (1.0f / 16.0f);
}

R3D_INLINE float evaluate_shadow_cascade_visibility(
    GpuShadowCascade casc,
    R3D_SHADOW_ARRAY_PARAM(shadow_maps),
    R3D_SAMPLER_PARAM(linear_clamp),
    R3D_SHADOW_SAMPLER_PARAM(shadow_cmp),
    uint   slice,
    float3 world_pos,
    float3 geo_normal,
    float3 L,
    float  penumbra_scale,
    float2 frag_xy,
    float  frame_index
) {
    float texel_size = max(casc.texel_size_bias_type.x, 1.0f / 4096.0f);
    float const_bias = casc.texel_size_bias_type.y;
    float normal_bias = casc.texel_size_bias_type.z;
    uint  shadow_type = uint(casc.texel_size_bias_type.w + 0.5f);

    float NoL = clamp(dot(geo_normal, L), 0.0f, 1.0f);
    float sin_theta = sqrt(max(1.0f - NoL * NoL, 0.0f));

    float res_bias_scale = clamp(texel_size * 2048.0f, 0.45f, 2.25f);
    float eff_normal_bias = normal_bias * res_bias_scale * (0.24f + 0.68f * sin_theta);
    float eff_slope_bias = const_bias * res_bias_scale * (0.50f + 1.10f * sin_theta);

    float3 biased_pos = world_pos + geo_normal * eff_normal_bias;

    float4 clip = casc.light_view_proj * float4(biased_pos, 1.0f);
    if (abs(clip.w) < 1e-6f) {
        return 1.0f;
    }
    float3 ndc = clip.xyz / clip.w;
    float2 uv = ndc_to_uv(ndc.xy);

    if (uv.x <= 0.002f || uv.x >= 0.998f || uv.y <= 0.002f || uv.y >= 0.998f || ndc.z <= 0.0f || ndc.z >= 1.0f) {
        return 1.0f;
    }

    float z_ref = clamp(ndc.z + eff_slope_bias, 0.0f, 1.0f);

    float vis = (shadow_type == kShadowTypePCSS)
        ? sample_shadow_pcss(
              shadow_maps, linear_clamp, shadow_cmp,
              uv, slice, z_ref, texel_size,
              max(penumbra_scale, 0.25f), frag_xy, frame_index
          )
        : sample_shadow_pcf3x3(
              shadow_maps, shadow_cmp, uv, slice, z_ref, texel_size, frag_xy
          );

    float2 edge = min(uv, float2(1.0f) - uv);
    float border = smoothstep(0.002f, 0.035f, min(edge.x, edge.y));
    return mix(1.0f, vis, border);
}

R3D_INLINE float evaluate_fiber_cascade_shadow_visibility(
    GpuShadowCascade casc,
    R3D_SHADOW_ARRAY_PARAM(shadow_maps),
    R3D_SHADOW_SAMPLER_PARAM(shadow_cmp),
    uint   slice,
    float3 world_pos,
    float3 macro_normal,
    float3 L,
    float2 frag_xy,
    float  frame_index
) {
    float texel_size = max(casc.texel_size_bias_type.x, 1.0f / 4096.0f);
    float const_bias = casc.texel_size_bias_type.y;
    float normal_bias = casc.texel_size_bias_type.z;

    float NoL = clamp(dot(macro_normal, L), 0.0f, 1.0f);
    float sin_theta = sqrt(max(1.0f - NoL * NoL, 0.0f));
    float res_bias_scale = clamp(texel_size * 2048.0f, 0.45f, 2.25f);
    float eff_normal_bias = normal_bias * res_bias_scale * (0.35f + 0.65f * sin_theta);
    float eff_slope_bias = const_bias * res_bias_scale * (0.55f + 1.05f * sin_theta);

    float3 biased_pos = world_pos + macro_normal * eff_normal_bias;
    float4 clip = casc.light_view_proj * float4(biased_pos, 1.0f);
    if (abs(clip.w) < 1e-6f) {
        return 1.0f;
    }
    float3 ndc = clip.xyz / clip.w;
    float2 uv = ndc_to_uv(ndc.xy);
    if (uv.x <= 0.002f || uv.x >= 0.998f || uv.y <= 0.002f || uv.y >= 0.998f || ndc.z <= 0.0f || ndc.z >= 1.0f) {
        return 1.0f;
    }

    float z_ref = clamp(ndc.z + eff_slope_bias, 0.0f, 1.0f);
    float phi = interleaved_gradient_noise(frag_xy, frame_index) * kTwoPi;
    float radius = texel_size * 1.65f;
    float vis = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        float2 offs = vogel_disk_sample(i, 4u, phi) * radius;
        float2 suv = clamp(uv + offs, float2(0.001f), float2(0.999f));
        vis += R3D_SAMPLE_SHADOW_CMP(shadow_maps, shadow_cmp, suv, slice, z_ref);
    }
    vis *= 0.25f;

    float2 edge = min(uv, float2(1.0f) - uv);
    float border = smoothstep(0.002f, 0.035f, min(edge.x, edge.y));
    return mix(1.0f, vis, border);
}

// ============================================================================
// Debug Inspection View Selector
// ============================================================================

R3D_INLINE float3 apply_debug_view_mode(
    uint   debug_mode,
    float3 final_color,
    float3 albedo,
    float3 world_normal,
    float  roughness,
    float  metallic,
    float  ao,
    float3 direct_light,
    float3 indirect_ibl,
    float  key_shadow,
    float3 emissive_sss
) {
    if (debug_mode == kDebugViewAlbedo)            { return albedo; }
    if (debug_mode == kDebugViewWorldNormal)       { return world_normal * 0.5f + 0.5f; }
    if (debug_mode == kDebugViewRoughnessMetallic) { return float3(roughness, metallic, 0.0f); }
    if (debug_mode == kDebugViewOverdraw)          { return float3(0.125f); }
    if (debug_mode == kDebugViewAO)                { return float3(ao); }
    if (debug_mode == kDebugViewScreenVelocity)    { return direct_light; }
    if (debug_mode == kDebugViewSsrConfidence)     { return indirect_ibl; }
    if (debug_mode == kDebugViewShadow)            { return float3(key_shadow); }
    if (debug_mode == kDebugViewSubsurfaceMask)    { return emissive_sss; }
    if (debug_mode == kDebugViewFiberGeometry ||
        debug_mode == kDebugViewFiberFlatUnlit ||
        debug_mode == kDebugViewFiberCoverage ||
        debug_mode == kDebugViewFiberStrandId) {
        float clay = 0.025f + 0.035f * clamp(world_normal.y * 0.4f + world_normal.z * 0.6f + 0.5f, 0.0f, 1.0f);
        return float3(clay);
    }
    if (debug_mode == kDebugViewFiberDiffuse ||
        debug_mode == kDebugViewFiberSpecular ||
        debug_mode == kDebugViewFiberTransmission) {
        return float3(0.0f);
    }
    return final_color;
}

#endif // PRIMAT_RENDER3D_BRDF_SHARED_H
