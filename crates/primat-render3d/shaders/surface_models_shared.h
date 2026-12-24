// PRI'MAT Engine — Single-Source Procedural Noise, Voronoi Relief, Cylindrical Fiber BCSDF,
// Composable Area Catchlights & Studio HDR IBL Helpers (Metal 3.1 & Vulkan 1.4).

#ifndef PRIMAT_RENDER3D_SURFACE_MODELS_SHARED_H
#define PRIMAT_RENDER3D_SURFACE_MODELS_SHARED_H

#include "common_shared.h"

// ============================================================================
// Deterministic Procedural Noise & Voronoi Micro-Relief Primitives
// ============================================================================

R3D_INLINE float hash21(float2 p) {
    float3 p3 = fract(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.x + p3.y) * p3.z);
}

R3D_INLINE float noise2d(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    return mix(
        mix(hash21(i), hash21(i + float2(1.0f, 0.0f)), u.x),
        mix(hash21(i + float2(0.0f, 1.0f)), hash21(i + float2(1.0f, 1.0f)), u.x),
        u.y
    );
}

R3D_INLINE float fbm2d(float2 p_in) {
    float v = 0.0f;
    float a = 0.5f;
    float2 p = p_in;
    for (int i = 0; i < 4; ++i) {
        v += a * noise2d(p);
        p = p * 2.03f + float2(13.1f, 7.7f);
        a *= 0.5f;
    }
    return v;
}

R3D_INLINE float hash31(float3 p) {
    float3 p3 = fract(p * 0.1031f);
    p3 += dot(p3, p3.zyx + 31.32f);
    return fract((p3.x + p3.y) * p3.z);
}

R3D_INLINE float3 hash33(float3 p) {
    float3 p3 = fract(p * float3(0.1031f, 0.1030f, 0.0973f));
    p3 += dot(p3, p3.yxz + 33.33f);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

R3D_INLINE float noise3d(float3 p) {
    float3 i = floor(p);
    float3 f = fract(p);
    float3 u = f * f * (3.0f - 2.0f * f);

    float n000 = hash31(i + float3(0.0f, 0.0f, 0.0f));
    float n100 = hash31(i + float3(1.0f, 0.0f, 0.0f));
    float n010 = hash31(i + float3(0.0f, 1.0f, 0.0f));
    float n110 = hash31(i + float3(1.0f, 1.0f, 0.0f));
    float n001 = hash31(i + float3(0.0f, 0.0f, 1.0f));
    float n101 = hash31(i + float3(1.0f, 0.0f, 1.0f));
    float n011 = hash31(i + float3(0.0f, 0.0f, 1.0f));
    float n111 = hash31(i + float3(1.0f, 1.0f, 1.0f));

    float nx00 = mix(n000, n100, u.x);
    float nx10 = mix(n010, n110, u.x);
    float nx01 = mix(n001, n101, u.x);
    float nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

R3D_INLINE float voronoi_cells_3d(float3 p_meters, float freq) {
    float3 st = p_meters * freq;
    float3 base = floor(st - 0.5f);
    float3 f_st = st - base;
    float min_d2 = 1.0f;
    for (int z = 0; z <= 1; ++z) {
        for (int y = 0; y <= 1; ++y) {
            for (int x = 0; x <= 1; ++x) {
                float3 nb = float3(float(x), float(y), float(z));
                float3 h = hash33(base + nb);
                float3 pt = nb + 0.24f + 0.52f * h;
                float3 d = pt - f_st;
                min_d2 = min(min_d2, dot(d, d));
            }
        }
    }
    return smoothstep(0.0f, 0.36f, sqrt(min_d2));
}

R3D_INLINE float voronoi_cells_2d(float2 uv, float freq) {
    float2 st = uv * freq;
    float2 i_st = floor(st);
    float2 f_st = fract(st);
    float min_d = 1.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float2 nb = float2(float(x), float(y));
            float2 h = float2(
                hash21(i_st + nb + float2(1.7f, 3.1f)),
                hash21(i_st + nb + float2(8.3f, 5.9f))
            );
            float2 pt = nb + 0.18f + 0.64f * h;
            min_d = min(min_d, length(pt - f_st));
        }
    }
    return 1.0f - smoothstep(0.05f, 0.58f, min_d);
}

// ============================================================================
// Physically Based Cylindrical Strand LoD, Subpixel AA & Marschner/Chiang BCSDF
// ============================================================================

struct FiberVertexExpansion {
    float3 world_pos;
    float3 side_vec;
    float  subpixel_coverage;
    float  optical_diameter_px;
    float  raster_diameter_px;
    int    profile_id;
    float  strand_seed;
};

R3D_INLINE FiberVertexExpansion eval_cylindrical_fiber_expansion(
    float3 center_world,
    float3 T_world,
    float  signed_radius_m,
    float2 uv1,
    float3 observer_pos_or_dir,
    bool   is_ortho_observer,
    float  pixel_world_scale,
    float  min_pixel_width,
    float3 fallback_normal,
    bool   disable_lod_decimation
) {
    FiberVertexExpansion res;
    res.world_pos = center_world;
    res.side_vec = float3(1.0f, 0.0f, 0.0f);
    res.subpixel_coverage = 1.0f;
    res.optical_diameter_px = 2.0f;
    res.raster_diameter_px = 3.65f;

    float raw_tag = max(uv1.y, 0.0f);
    res.profile_id = int(floor(raw_tag + 1e-4f));
    res.strand_seed = clamp(fract(raw_tag), 0.001f, 0.999f);

    float phys_r = abs(signed_radius_m);

    float3 V_dir = is_ortho_observer
        ? observer_pos_or_dir
        : safe_norm3(observer_pos_or_dir - center_world, float3(0.0f, 0.0f, 1.0f));
    float3 raw_side = cross(T_world, V_dir);
    float sin_tv = length(raw_side);
    float3 n_fallback = cross(T_world, fallback_normal);
    if (dot(n_fallback, n_fallback) < 1e-8f) {
        float3 t_ortho;
        float3 b_ortho;
        build_orthonormal_basis(T_world, t_ortho, b_ortho);
        n_fallback = t_ortho;
    } else {
        n_fallback = normalize(n_fallback);
    }
    if (sin_tv > 1e-5f) {
        float3 cam_side = raw_side / sin_tv;
        if (dot(cam_side, n_fallback) < 0.0f) {
            n_fallback = -n_fallback;
        }
        float cam_w = smoothstep(0.04f, 0.22f, sin_tv);
        res.side_vec = safe_norm3(mix(n_fallback, cam_side, cam_w), cam_side);
    } else {
        res.side_vec = n_fallback;
    }

    if (res.profile_id < 10) {
        if (phys_r >= 0.00014f) {
            res.world_pos = center_world + res.side_vec * signed_radius_m;
        }
        return res;
    }

    float dist_obs = is_ortho_observer ? 1.0f : max(length(observer_pos_or_dir - center_world), 0.015f);
    float px_size_m = max(dist_obs * max(pixel_world_scale, 1e-6f), 1e-6f);
    float phys_d = max(phys_r * 2.0f, 1e-6f);
    float q = phys_d / px_size_m;

    float rho_min = 0.28f;
    float q_ref = 0.44f;
    float agg_gain = 1.02f;
    if (res.profile_id == 11) {
        rho_min = 0.42f;
        q_ref = 0.38f;
        agg_gain = 1.05f;
    } else if (res.profile_id == 12) {
        rho_min = 0.25f;
        q_ref = 0.56f;
        agg_gain = 1.32f;
    } else if (res.profile_id == 13) {
        rho_min = 0.08f;
        q_ref = 0.26f;
        agg_gain = 1.0f;
    }

    float rho = 1.0f;
    float rank_fade = 1.0f;
    if (!disable_lod_decimation) {
        rho = clamp(pow(clamp(q / q_ref, 0.0f, 1.0f), 0.68f), rho_min, 1.0f);
        float fade_band = 0.10f;
        rank_fade = (rho >= 0.995f)
            ? 1.0f
            : (1.0f - smoothstep(max(rho - fade_band, 0.0f), rho + 0.015f, res.strand_seed));

        if (rank_fade <= 0.002f) {
            res.subpixel_coverage = 0.0f;
            res.optical_diameter_px = 0.0f;
            res.raster_diameter_px = 0.0f;
            return res;
        }
    }

    float opt_d = disable_lod_decimation ? phys_d : ((phys_d / max(rho, 0.04f)) * agg_gain);
    float opt_d_px = opt_d / px_size_m;
    float aa_pad_px = clamp(min_pixel_width, 1.15f, 2.20f);
    float raster_d_px = opt_d_px + aa_pad_px;
    float raster_d = raster_d_px * px_size_m;

    res.subpixel_coverage = clamp(rank_fade, 0.0f, 1.0f);
    res.optical_diameter_px = opt_d_px;
    res.raster_diameter_px = raster_d_px;

    float side_sign = (signed_radius_m >= 0.0f) ? 1.0f : -1.0f;
    res.world_pos = center_world + res.side_vec * (side_sign * 0.5f * raster_d);
    return res;
}

R3D_INLINE float eval_cylindrical_fiber_coverage(
    float u_across,
    float v_along,
    float subpixel_coverage,
    float optical_diameter_px,
    int   profile_id,
    float stylize,
    float raster_diameter_px
) {
    if (subpixel_coverage <= 0.001f || optical_diameter_px <= 1e-4f) {
        return 0.0f;
    }
    float h = u_across * 2.0f - 1.0f;
    float abs_h = abs(h);

    float root_emerge = (profile_id == 12 || profile_id == 11)
        ? smoothstep(0.0f, 0.035f, v_along)
        : smoothstep(0.0f, 0.018f, v_along);
    float tip_start = (profile_id == 11) ? 0.58f : ((profile_id == 12) ? 0.62f : 0.72f);
    float tip_taper = 1.0f - smoothstep(tip_start, 1.0f, v_along) * mix(0.86f, 0.40f, stylize);

    float eff_d_px = max(optical_diameter_px * tip_taper, 0.0f);
    float eff_raster_px = (raster_diameter_px > 0.01f) ? raster_diameter_px : (optical_diameter_px + 1.65f);
    float x_px = abs_h * (0.5f * eff_raster_px);

    float peak_cov = min(1.0f, eff_d_px);
    if (peak_cov <= 1e-5f) {
        return 0.0f;
    }
    float u = clamp((0.5f * eff_d_px + 0.5f - x_px) / peak_cov, 0.0f, 1.0f);
    float cross_cov = peak_cov * (u * u * (3.0f - 2.0f * u));

    return clamp(cross_cov * root_emerge * subpixel_coverage, 0.0f, 1.0f);
}

R3D_INLINE float marschner_longitudinal_m(float delta_theta, float beta) {
    float b = max(beta, 0.055f);
    float inv_b = 1.0f / b;
    float u = delta_theta * inv_b;
    return 0.39894228f * inv_b * exp(-0.5f * min(u * u, 32.0f));
}

struct HairBcsdfLobes {
    float3 diffuse;
    float3 specular;
    float3 transmission;
};

R3D_INLINE HairBcsdfLobes eval_marschner_chiang_hair_lobes(
    float3 T,
    float3 N_macro,
    float3 V,
    float3 L,
    float3 T_cortex,
    float  long_roughness,
    float  h_offset,
    float  canopy_exp,
    float  strand_glint,
    float  sheen_scale,
    float  trt_scale,
    float  tt_scale,
    float3 illuminance
) {
    float sin_ti = clamp(dot(T, L), -0.999f, 0.999f);
    float sin_tr = clamp(dot(T, V), -0.999f, 0.999f);
    float theta_i = asin(sin_ti);
    float theta_r = asin(sin_tr);
    float theta_h = 0.5f * (theta_i + theta_r);
    float theta_d = 0.5f * (theta_i - theta_r);
    float cos_ti = sqrt(max(1.0f - sin_ti * sin_ti, 0.04f));
    float cos_td = max(cos(theta_d), 0.35f);

    float alpha = -0.0454f + strand_glint * 0.020f;
    float beta_r   = clamp(long_roughness * 0.68f, 0.095f, 0.36f);
    float beta_tt  = clamp(beta_r * 0.72f, 0.075f, 0.28f);
    float beta_trt = clamp(beta_r * 1.90f, 0.16f, 0.55f);

    float M_R   = marschner_longitudinal_m(theta_h - alpha, beta_r);
    float M_TT  = marschner_longitudinal_m(theta_h + 0.5f * alpha, beta_tt);
    float M_TRT = marschner_longitudinal_m(theta_h + 1.5f * alpha, beta_trt);

    float3 L_perp = L - T * sin_ti;
    float3 V_perp = V - T * sin_tr;
    float lp_len2 = dot(L_perp, L_perp);
    float vp_len2 = dot(V_perp, V_perp);
    float cos_phi = (lp_len2 > 1e-6f && vp_len2 > 1e-6f)
        ? clamp(dot(L_perp, V_perp) * r3d_rsqrt(lp_len2 * vp_len2), -1.0f, 1.0f)
        : 0.0f;

    float cos_half_phi = sqrt(max(0.5f * (1.0f + cos_phi), 0.0f));
    float sin_half_phi = sqrt(max(0.5f * (1.0f - cos_phi), 0.0f));

    float cos_inc = clamp(cos_td * max(cos_half_phi, 0.22f), 0.0f, 1.0f);
    float one_m = 1.0f - cos_inc;
    float one_m2 = one_m * one_m;
    float F_R = 0.04652f + (1.0f - 0.04652f) * (one_m2 * one_m2 * one_m);

    float sin_td = sin(theta_d);
    float cos_tt = sqrt(max(1.0f - (sin_td * sin_td) / (1.55f * 1.55f), 0.35f));
    float3 T_safe = clamp(T_cortex, float3(0.002f), float3(0.965f));
    float3 A_single = pow(T_safe, float3(0.85f / cos_tt));

    float macro_ndotl = dot(N_macro, L);
    float macro_front_gate = smoothstep(-0.35f, 0.45f, macro_ndotl);
    float cyl_round = sqrt(max(1.0f - 0.58f * h_offset * h_offset, 0.14f));

    float foreshorten_refl  = cos_ti / max(cos_td, 0.55f);
    float foreshorten_trans = cos_ti / max(cos_td * cos_tt, 0.65f);

    float N_R = 0.22f * cos_half_phi * cyl_round;
    float3 S_R = float3(M_R * N_R * F_R * clamp(sheen_scale, 0.0f, 1.6f) * macro_front_gate * foreshorten_refl);

    float N_TT = 0.42f * pow(sin_half_phi, 4.0f);
    float one_minus_F = 1.0f - F_R;
    float eff_tt_scale = (kSpecHasSubsurface ? clamp(tt_scale, 0.0f, 1.15f) : 0.0f) * 0.72f;
    float3 S_TT = A_single * (M_TT * N_TT * (one_minus_F * one_minus_F) * eff_tt_scale * (0.28f + 0.72f * canopy_exp) * foreshorten_trans);

    float caustic = 0.22f + 0.44f * exp(-pow((abs(h_offset) - 0.52f) / 0.24f, 2.0f));
    float N_TRT = caustic * pow(cos_half_phi, 1.4f);
    float3 S_TRT = (A_single * A_single) * (M_TRT * N_TRT * (one_minus_F * one_minus_F * 0.12f) * clamp(trt_scale, 0.0f, 1.5f) * macro_front_gate * foreshorten_refl);

    float3 A_ms = (T_safe * 0.32f) / max(float3(1.0f) - T_safe * 0.65f, float3(0.10f));
    float optical_layers = (1.0f - canopy_exp) * 2.25f + (1.0f - smoothstep(-0.45f, 0.75f, macro_ndotl)) * 1.65f;
    float3 trans_base = clamp(T_safe * 0.88f + float3(0.08f), float3(0.10f), float3(0.94f));
    float3 deep_trans = pow(trans_base, float3(optical_layers * 0.68f));
    float3 S_ms = min(A_ms, float3(0.92f)) * deep_trans * (one_minus_F * cos_ti * kInvPi * (0.65f + 0.35f * cyl_round));

    HairBcsdfLobes res;
    res.diffuse      = max(S_ms, float3(0.0f)) * illuminance;
    res.specular     = max(S_R + S_TRT, float3(0.0f)) * illuminance;
    res.transmission = max(S_TT, float3(0.0f)) * illuminance;
    return res;
}

/// Generic single-emitter area softbox highlight reflection for standard dielectric domes.
R3D_INLINE float4 eval_area_softbox_highlight(float3 N, float3 V, float3 light_dir, float intensity) {
    if (intensity <= 1e-4f) {
        return float4(0.0f);
    }
    float3 R = reflect(-V, N);
    float3 L_key = safe_norm3(light_dir, float3(0.45f, 0.52f, 0.72f));

    float3 up_ref = (abs(L_key.y) < 0.94f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 box_right = safe_norm3(cross(up_ref, L_key), float3(1.0f, 0.0f, 0.0f));
    float3 box_up = safe_norm3(cross(L_key, box_right), float3(0.0f, 1.0f, 0.0f));

    float rk = dot(R, L_key);
    if (rk <= 0.25f) {
        return float4(0.0f);
    }
    float2 p_rect = float2(dot(R, box_right), dot(R, box_up)) / max(rk, 0.25f);
    float2 half_sz = float2(0.185f, 0.235f);
    float cr = 0.042f;
    float2 q = abs(p_rect) - (half_sz - float2(cr));
    float sdf = length(max(q, float2(0.0f))) + min(max(q.x, q.y), 0.0f) - cr;
    float aa = max(r3d_fwidth(sdf), 0.012f);
    float mask = 1.0f - smoothstep(-aa * 0.6f, aa * 1.4f + 0.014f, sdf);
    float falloff = 1.0f - 0.16f * smoothstep(0.0f, 0.24f, length(p_rect));
    float w = mask * falloff * intensity;
    return float4(float3(1.15f, 1.12f, 1.08f) * w, clamp(w * 0.80f, 0.0f, 0.85f));
}

/// Composable dual-emitter studio area catchlights (primary rounded-rect softbox + optional window mullions
/// + opposite octagonal cool fill emitter, 1:1 parity with `eval_studio_cornea_catchlights`).
R3D_INLINE float4 eval_composable_area_catchlights(
    float3                     N,
    float3                     V,
    float2                     uv0,
    GpuDielectricShellMaterial mat
) {
    float raw_intensity = mat.catch_key_dir_intensity.w;
    if (raw_intensity <= 1e-4f) {
        return float4(0.0f);
    }

    float eff_intensity = raw_intensity;
    float2 rad_fade = mat.catch_uv_fade_pad.xy;
    if (rad_fade.y > rad_fade.x && rad_fade.y > 1e-4f) {
        float dome_uv_r = length(uv0 - float2(0.5f));
        float dome_mask = 1.0f - smoothstep(rad_fade.x, rad_fade.y, dome_uv_r);
        float uv_per_px = max(0.5f * (length(r3d_dfdx(uv0)) + length(r3d_dfdy(uv0))), 1e-5f);
        float dome_radius_px = rad_fade.y / uv_per_px;
        float size_atten = mix(0.28f, 1.0f, smoothstep(2.0f, 8.5f, dome_radius_px));
        eff_intensity *= dome_mask * size_atten;
    }
    if (eff_intensity <= 1e-4f) {
        return float4(0.0f);
    }

    float3 R = reflect(-V, N);
    float3 L_key = safe_norm3(mat.catch_key_dir_intensity.xyz, float3(0.45f, 0.52f, 0.72f));
    float3 up_ref = (abs(L_key.y) < 0.94f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 box_right = safe_norm3(cross(up_ref, L_key), float3(1.0f, 0.0f, 0.0f));
    float3 box_up = safe_norm3(cross(L_key, box_right), float3(0.0f, 1.0f, 0.0f));

    float3 catch_rgb = float3(0.0f);
    float catch_a = 0.0f;

    // 1. Primary rounded-rectangle softbox with optional cross-mullion window bars & center baffle
    float rk = dot(R, L_key);
    float2 p_rect = float2(dot(R, box_right), dot(R, box_up)) / max(rk, 0.25f);
    float2 half_sz = mat.catch_primary_geom.xy;
    float cr = min(mat.catch_primary_geom.z, min(half_sz.x, half_sz.y));
    float2 q = abs(p_rect) - (half_sz - float2(cr));
    float sdf = length(max(q, float2(0.0f))) + min(max(q.x, q.y), 0.0f) - cr;
    float aa = max(r3d_fwidth(sdf), 0.012f);
    if (rk > 0.25f) {
        float mask = 1.0f - smoothstep(-aa * 0.6f, aa * 1.4f + 0.014f, sdf);
        float baffle = 1.0f - mat.catch_primary_geom.w * smoothstep(0.0f, 0.24f, length(p_rect));
        float bar_w = max(mat.catch_mullions.w, 1e-4f);
        float bar_y_off = mat.catch_mullions.z;
        float window_bar = 1.0f
            - mat.catch_mullions.x * exp(-pow(p_rect.x / bar_w, 2.0f))
            - mat.catch_mullions.y * exp(-pow((p_rect.y - bar_y_off) / bar_w, 2.0f));
        float w = mask * baffle * clamp(window_bar, 0.65f, 1.0f) * eff_intensity;
        catch_rgb += mat.catch_primary_color_sec_scale.xyz * w;
        catch_a = max(catch_a, w * 0.82f);
    }

    // 2. Secondary opposite octagonal fill emitter
    float oct_rad = mat.catch_secondary_and_fade.w;
    float sec_scale = mat.catch_primary_color_sec_scale.w;
    if (oct_rad > 1e-4f && sec_scale > 1e-4f) {
        float3 L_fill = safe_norm3(
            float3(-L_key.x * 0.85f - L_key.z * 0.32f, 0.24f, L_key.z * 0.76f - L_key.x * 0.22f),
            float3(-0.62f, 0.28f, 0.72f)
        );
        float rf = dot(R, L_fill);
        float3 f_right = safe_norm3(cross(float3(0.0f, 1.0f, 0.0f), L_fill), float3(1.0f, 0.0f, 0.0f));
        float3 f_up = safe_norm3(cross(L_fill, f_right), float3(0.0f, 1.0f, 0.0f));
        float2 pf = float2(dot(R, f_right), dot(R, f_up)) / max(rf, 0.25f);
        float d_oct = max(length(pf), (abs(pf.x) + abs(pf.y)) * 0.74f) - oct_rad;
        float aaf = max(r3d_fwidth(d_oct), 0.015f);
        if (rf > 0.25f) {
            float f_mask = (1.0f - smoothstep(-aaf * 0.5f, aaf * 1.6f + 0.020f, d_oct)) * eff_intensity * sec_scale;
            catch_rgb += mat.catch_secondary_and_fade.xyz * f_mask;
            catch_a = max(catch_a, f_mask * 0.70f);
        }
    }

    return float4(catch_rgb, clamp(catch_a, 0.0f, 0.86f));
}

/// Default 3-Softbox HDR Radiance function (1:1 studio environment).
R3D_INLINE float3 eval_studio_hdr_radiance(float3 dir, float roughness) {
    float alpha2 = max(roughness * roughness, 1e-3f);
    float sky_t = clamp(dir.y * 0.5f + 0.5f, 0.0f, 1.0f);
    float3 rad = mix(float3(0.14f, 0.15f, 0.18f), float3(0.38f, 0.44f, 0.54f), sky_t);

    {
        float3 box_dir = normalize(float3(0.45f, 0.52f, 0.72f));
        float k_sharp = 28.0f;
        float k_eff = k_sharp / (1.0f + k_sharp * alpha2 * 2.2f);
        float energy_norm = (k_eff + 1.0f) / (k_sharp + 1.0f);
        float cos_a = clamp(dot(dir, box_dir), -1.0f, 1.0f);
        rad += float3(7.2f, 6.8f, 6.2f) * (energy_norm * exp(-k_eff * (1.0f - cos_a)));
    }
    {
        float3 box_dir = normalize(float3(-0.62f, 0.34f, 0.70f));
        float k_sharp = 18.0f;
        float k_eff = k_sharp / (1.0f + k_sharp * alpha2 * 2.2f);
        float energy_norm = (k_eff + 1.0f) / (k_sharp + 1.0f);
        float cos_a = clamp(dot(dir, box_dir), -1.0f, 1.0f);
        rad += float3(2.2f, 2.6f, 3.3f) * (energy_norm * exp(-k_eff * (1.0f - cos_a)));
    }
    {
        float3 box_dir = normalize(float3(0.0f, 0.94f, -0.34f));
        float k_sharp = 32.0f;
        float k_eff = k_sharp / (1.0f + k_sharp * alpha2 * 2.2f);
        float energy_norm = (k_eff + 1.0f) / (k_sharp + 1.0f);
        float cos_a = clamp(dot(dir, box_dir), -1.0f, 1.0f);
        rad += float3(3.2f, 3.2f, 3.4f) * (energy_norm * exp(-k_eff * (1.0f - cos_a)));
    }
    return rad;
}

R3D_INLINE float3 cubemap_face_dir(uint face, float u, float v) {
    if (face == 0u) { return normalize(float3( 1.0f, -v, -u)); }
    if (face == 1u) { return normalize(float3(-1.0f, -v,  u)); }
    if (face == 2u) { return normalize(float3( u,  1.0f,  v)); }
    if (face == 3u) { return normalize(float3( u, -1.0f, -v)); }
    if (face == 4u) { return normalize(float3( u, -v,  1.0f)); }
    return normalize(float3(-u, -v, -1.0f));
}

#endif // PRIMAT_RENDER3D_SURFACE_MODELS_SHARED_H
