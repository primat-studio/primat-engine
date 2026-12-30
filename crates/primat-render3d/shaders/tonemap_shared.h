// PRI'MAT Engine — Single-Source IBL Sampling, GTAO/TAA/Bloom Math & 6 Analytical Tone Mappers
// Shared 1:1 between Metal 3.1 and Vulkan 1.4.

#ifndef PRIMAT_RENDER3D_TONEMAP_SHARED_H
#define PRIMAT_RENDER3D_TONEMAP_SHARED_H

#include "brdf_shared.h"

// ============================================================================
// Hammersley & GGX Importance Sampling (IBL / DFG Bake)
// ============================================================================

R3D_INLINE float radical_inverse_vdc(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10f;
}

R3D_INLINE float2 hammersley_2d(uint i, uint n) {
    return float2(float(i) / float(max(n, 1u)), radical_inverse_vdc(i));
}

R3D_INLINE float3 importance_sample_ggx(float2 xi, float3 N, float alpha) {
    float a2 = alpha * alpha;
    float phi = kTwoPi * xi.x;
    float cos_theta = sqrt(max((1.0f - xi.y) / max(1.0f + (a2 - 1.0f) * xi.y, 1e-6f), 0.0f));
    float sin_theta = sqrt(max(1.0f - cos_theta * cos_theta, 0.0f));

    float3 H_local = float3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);

    float3 T;
    float3 B;
    build_orthonormal_basis(N, T, B);
    return safe_norm3(T * H_local.x + B * H_local.y + N * H_local.z, N);
}

// ============================================================================
// GTAO, Karis TAA, Bloom Prefilter & HDR-CAS Shared Helpers
// ============================================================================

R3D_INLINE float gtao_integrate_arc(float h1, float h2, float n_angle) {
    float cos_n = cos(n_angle);
    float sin_n = sin(n_angle);
    float a1 = -cos(2.0f * h1 - n_angle) + cos_n + 2.0f * h1 * sin_n;
    float a2 = -cos(2.0f * h2 - n_angle) + cos_n + 2.0f * h2 * sin_n;
    return 0.25f * (a1 + a2);
}

R3D_INLINE float3 tonemap_karis(float3 c) {
    return c / (1.0f + max(luminance_rec709(max(c, float3(0.0f))), 0.0f));
}

R3D_INLINE float3 untonemap_karis(float3 c) {
    return c / max(1.0f - max(luminance_rec709(max(c, float3(0.0f))), 0.0f), 1e-4f);
}

R3D_INLINE float3 bloom_prefilter(float3 c, float threshold, float knee, float highlight_clamp) {
    float3 clamped = min(max(c, float3(0.0f)), float3(highlight_clamp));
    float br = max(clamped.r, max(clamped.g, clamped.b));
    float soft = clamp(br - threshold + knee, 0.0f, 2.0f * knee);
    soft = (soft * soft) / max(4.0f * knee, 1e-5f);
    float contrib = max(soft, br - threshold) / max(br, 1e-5f);
    return clamped * max(contrib, 0.0f);
}

R3D_INLINE float karis_weight(float3 c) {
    return 1.0f / (1.0f + luminance_rec709(max(c, float3(0.0f))));
}

R3D_INLINE float3 cas_hdr_encode(float3 x) {
    float3 p = max(x, float3(0.0f));
    return p / (float3(1.0f) + p);
}

R3D_INLINE float3 cas_hdr_decode(float3 y) {
    float3 c = clamp(y, float3(0.0f), float3(0.9999f));
    return c / max(float3(1.0f) - c, float3(1e-4f));
}

R3D_INLINE float3 sample_catmull_rom_5tap_2d(
    R3D_TEX2D_PARAM(tex),
    R3D_SAMPLER_PARAM(linear_clamp),
    float2 uv,
    float2 tex_size
) {
    float2 sample_pos = uv * tex_size;
    float2 tex_pos1 = floor(sample_pos - 0.5f) + 0.5f;
    float2 f = sample_pos - tex_pos1;

    float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    float2 w3 = f * f * (-0.5f + 0.5f * f);

    float2 w12 = w1 + w2;
    float2 offset12 = w2 / max(w12, float2(1e-5f));

    float2 inv_sz = 1.0f / tex_size;
    float2 tc0  = (tex_pos1 - 1.0f) * inv_sz;
    float2 tc3  = (tex_pos1 + 2.0f) * inv_sz;
    float2 tc12 = (tex_pos1 + offset12) * inv_sz;

    float3 res = float3(0.0f);
    res += R3D_SAMPLE_2D_LOD(tex, linear_clamp, float2(tc12.x, tc0.y),  0.0f).rgb * (w12.x * w0.y);
    res += R3D_SAMPLE_2D_LOD(tex, linear_clamp, float2(tc0.x,  tc12.y), 0.0f).rgb * (w0.x  * w12.y);
    res += R3D_SAMPLE_2D_LOD(tex, linear_clamp, float2(tc12.x, tc12.y), 0.0f).rgb * (w12.x * w12.y);
    res += R3D_SAMPLE_2D_LOD(tex, linear_clamp, float2(tc3.x,  tc12.y), 0.0f).rgb * (w3.x  * w12.y);
    res += R3D_SAMPLE_2D_LOD(tex, linear_clamp, float2(tc12.x, tc3.y),  0.0f).rgb * (w12.x * w3.y);

    float total_w = (w12.x * w0.y) + (w0.x * w12.y) + (w12.x * w12.y) + (w3.x * w12.y) + (w12.x * w3.y);
    return max(res / max(total_w, 1e-5f), float3(0.0f));
}

R3D_INLINE float3 apply_spatial_edge_aa_2d(
    R3D_TEX2D_PARAM(hdr_tex),
    R3D_SAMPLER_PARAM(linear_clamp),
    float2 uv,
    float2 inv_res
) {
    float3 c_m  = R3D_SAMPLE_2D(hdr_tex, linear_clamp, uv).rgb;
    float3 c_nw = R3D_SAMPLE_2D(hdr_tex, linear_clamp, uv + float2(-1.0f, -1.0f) * inv_res).rgb;
    float3 c_ne = R3D_SAMPLE_2D(hdr_tex, linear_clamp, uv + float2( 1.0f, -1.0f) * inv_res).rgb;
    float3 c_sw = R3D_SAMPLE_2D(hdr_tex, linear_clamp, uv + float2(-1.0f,  1.0f) * inv_res).rgb;
    float3 c_se = R3D_SAMPLE_2D(hdr_tex, linear_clamp, uv + float2( 1.0f,  1.0f) * inv_res).rgb;

    float l_m  = sqrt(max(luminance_rec709(max(c_m,  float3(0.0f))), 0.0f));
    float l_nw = sqrt(max(luminance_rec709(max(c_nw, float3(0.0f))), 0.0f));
    float l_ne = sqrt(max(luminance_rec709(max(c_ne, float3(0.0f))), 0.0f));
    float l_sw = sqrt(max(luminance_rec709(max(c_sw, float3(0.0f))), 0.0f));
    float l_se = sqrt(max(luminance_rec709(max(c_se, float3(0.0f))), 0.0f));

    float l_min = min(l_m, min(min(l_nw, l_ne), min(l_sw, l_se)));
    float l_max = max(l_m, max(max(l_nw, l_ne), max(l_sw, l_se)));
    float range = l_max - l_min;
    if (range < max(0.045f, l_max * 0.125f)) {
        return c_m;
    }

    float2 dir = float2(
        -((l_nw + l_ne) - (l_sw + l_se)),
         ((l_nw + l_sw) - (l_ne + l_se))
    );
    float dir_reduce = max((l_nw + l_ne + l_sw + l_se) * 0.03125f, 1.0f / 128.0f);
    float rcp_dir_min = 1.0f / (min(abs(dir.x), abs(dir.y)) + dir_reduce);
    dir = clamp(dir * rcp_dir_min, float2(-4.0f), float2(4.0f)) * inv_res;

    float3 rgb_a = 0.5f * (
        R3D_SAMPLE_2D(hdr_tex, linear_clamp, uv + dir * (1.0f / 3.0f - 0.5f)).rgb +
        R3D_SAMPLE_2D(hdr_tex, linear_clamp, uv + dir * (2.0f / 3.0f - 0.5f)).rgb
    );
    float3 rgb_b = rgb_a * 0.5f + 0.25f * (
        R3D_SAMPLE_2D(hdr_tex, linear_clamp, uv + dir * -0.5f).rgb +
        R3D_SAMPLE_2D(hdr_tex, linear_clamp, uv + dir *  0.5f).rgb
    );
    float l_b = sqrt(max(luminance_rec709(max(rgb_b, float3(0.0f))), 0.0f));
    return (l_b < l_min || l_b > l_max) ? rgb_a : rgb_b;
}

R3D_INLINE float3 apply_cas_sharpening_2d(
    R3D_TEX2D_PARAM(hdr_tex),
    R3D_SAMPLER_PARAM(linear_clamp),
    float2 uv,
    float2 step_uv,
    float3 center_hdr,
    float  sharpness
) {
    float3 c = cas_hdr_encode(center_hdr);
    float3 n = cas_hdr_encode(R3D_SAMPLE_2D(hdr_tex, linear_clamp, uv + float2( 0.0f, -1.0f) * step_uv).rgb);
    float3 s = cas_hdr_encode(R3D_SAMPLE_2D(hdr_tex, linear_clamp, uv + float2( 0.0f,  1.0f) * step_uv).rgb);
    float3 w = cas_hdr_encode(R3D_SAMPLE_2D(hdr_tex, linear_clamp, uv + float2(-1.0f,  0.0f) * step_uv).rgb);
    float3 e = cas_hdr_encode(R3D_SAMPLE_2D(hdr_tex, linear_clamp, uv + float2( 1.0f,  0.0f) * step_uv).rgb);

    float3 mn = min(c, min(min(n, s), min(w, e)));
    float3 mx = max(c, max(max(n, s), max(w, e)));

    float3 amp = clamp(min(mn, float3(2.0f) - mx) / max(mx, float3(1e-4f)), float3(0.0f), float3(1.0f));
    amp = sqrt(amp);
    float peak = -1.0f / mix(8.0f, 5.0f, clamp(sharpness, 0.0f, 1.0f));
    float3 w_c = amp * peak;

    float3 sharpened = (c + (n + s + w + e) * w_c) / max(float3(1.0f) + 4.0f * w_c, float3(0.25f));
    return cas_hdr_decode(clamp(sharpened, mn, mx));
}

// ============================================================================
// 6 Exact Analytical Filament Tone Mappers (AgX Punchy/Neutral, PBR Neutral, GT7, ACES, Hejl)
// ============================================================================

R3D_INLINE float3 agx_default_contrast_approx(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return + 15.5f    * x4 * x2
           - 40.14f   * x4 * x
           + 31.96f   * x4
           -  6.868f  * x2 * x
           +  0.4298f * x2
           +  0.1191f * x
           -  0.00232f;
}

R3D_INLINE float3 tonemap_agx(float3 color, bool punchy) {
    const float3x3 agx_inset = float3x3(
        float3(0.856627153315983f,  0.137318972929847f, 0.11189821299995f),
        float3(0.0951212405381588f, 0.761241990602591f, 0.0767994186031903f),
        float3(0.0482516061458583f, 0.101439036467562f, 0.811302368396859f)
    );
    const float3x3 agx_outset = float3x3(
        float3( 1.127100581814f, -0.141329763498f, -0.141329763498f),
        float3(-0.110606643097f,  1.157823702216f, -0.110606643097f),
        float3(-0.016493938718f, -0.016493938718f,  1.251936406595f)
    );

    float3 val = agx_inset * max(color, float3(0.0f));
    const float min_ev = -12.47393f;
    const float max_ev =   4.026069f;
    val = clamp(log2(max(val, float3(1e-10f))), float3(min_ev), float3(max_ev));
    val = (val - min_ev) / (max_ev - min_ev);
    val = clamp(agx_default_contrast_approx(val), float3(0.0f), float3(1.0f));

    if (punchy) {
        val = pow(max(val, float3(0.0f)), float3(1.35f));
        float luma = dot(val, float3(0.2627002f, 0.6779981f, 0.0593017f));
        val = clamp(float3(luma) + 1.4f * (val - float3(luma)), float3(0.0f), float3(1.0f));
    }

    val = agx_outset * val;
    return pow(max(val, float3(0.0f)), float3(2.2f));
}

R3D_INLINE float3 tonemap_pbr_neutral(float3 color) {
    color = max(color, float3(0.0f));
    const float start_compression = 0.8f - 0.04f;
    const float desaturation = 0.15f;

    float x = min(color.r, min(color.g, color.b));
    float offset = (x < 0.08f) ? (x - 6.25f * x * x) : 0.04f;
    color -= offset;

    float peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) {
        return color;
    }

    const float d = 1.0f - start_compression;
    float new_peak = 1.0f - d * d / (peak + d - start_compression);
    color *= new_peak / max(peak, 1e-6f);

    float g = 1.0f - 1.0f / (desaturation * (peak - new_peak) + 1.0f);
    return mix(color, float3(new_peak), g);
}

R3D_CONST float kGt7RefLum  = 100.0f;
R3D_CONST float kGt7Target  = 2.5f;
R3D_CONST float kGt7SdrCorr = 0.4f;
R3D_CONST float kGt7Mid     = 0.538f;
R3D_CONST float kGt7Linear  = 0.444f;
R3D_CONST float kGt7Toe     = 1.280f;
R3D_CONST float kGt7Ka      = 2.963333333f;
R3D_CONST float kGt7Kb      = -3.373573556f;
R3D_CONST float kGt7Kc      = -0.539568345f;

R3D_INLINE float gt7_smoothstep(float x, float e0, float e1) {
    if (x <= e0) { return 0.0f; }
    if (x >= e1) { return 1.0f; }
    float t = (x - e0) / (e1 - e0);
    return t * t * (3.0f - 2.0f * t);
}

R3D_INLINE float gt7_curve(float x) {
    if (x < 0.0f) { return 0.0f; }
    float w_lin = gt7_smoothstep(x, 0.0f, kGt7Mid);
    if (x < kGt7Linear * kGt7Target) {
        float toe = kGt7Mid * pow(x / kGt7Mid, kGt7Toe);
        return (1.0f - w_lin) * toe + w_lin * x;
    }
    return kGt7Ka + kGt7Kb * exp(x * kGt7Kc);
}

R3D_INLINE float3 gt7_pq_encode(float3 y) {
    const float m1 = 0.1593017578125f;
    const float m2 = 78.84375f;
    const float c1 = 0.8359375f;
    const float c2 = 18.8515625f;
    const float c3 = 18.6875f;
    float3 ym = pow(max(y, float3(0.0f)), float3(m1));
    return pow((c1 + c2 * ym) / (1.0f + c3 * ym), float3(m2));
}

R3D_INLINE float3 gt7_pq_decode(float3 e) {
    const float m1 = 0.1593017578125f;
    const float m2 = 78.84375f;
    const float c1 = 0.8359375f;
    const float c2 = 18.8515625f;
    const float c3 = 18.6875f;
    float3 ep = pow(max(e, float3(0.0f)), float3(1.0f / m2));
    return pow(max(ep - c1, float3(0.0f)) / max(c2 - c3 * ep, float3(1e-6f)), float3(1.0f / m1));
}

R3D_INLINE float3 gt7_rgb_to_ucs(float3 rgb) {
    float3 lms = float3(
        (1688.0f * rgb.r + 2146.0f * rgb.g +  262.0f * rgb.b) / 4096.0f,
        ( 683.0f * rgb.r + 2951.0f * rgb.g +  462.0f * rgb.b) / 4096.0f,
        (  99.0f * rgb.r +  309.0f * rgb.g + 3688.0f * rgb.b) / 4096.0f);
    float3 p = gt7_pq_encode(lms * (kGt7RefLum / 10000.0f));
    return float3(
        0.5f * p.x + 0.5f * p.y,
        ( 6610.0f * p.x - 13613.0f * p.y + 7003.0f * p.z) / 4096.0f,
        (17933.0f * p.x - 17390.0f * p.y -  543.0f * p.z) / 4096.0f);
}

R3D_INLINE float3 gt7_ucs_to_rgb(float3 ucs) {
    float3 p = float3(
        ucs.x + 0.00860903703793277f * ucs.y + 0.11102962500302599f * ucs.z,
        ucs.x - 0.00860903703793277f * ucs.y - 0.11102962500302599f * ucs.z,
        ucs.x + 0.56003133571067910f * ucs.y - 0.32062717498731880f * ucs.z);
    float3 lms = gt7_pq_decode(p) * (10000.0f / kGt7RefLum);
    return float3(
         3.43660669433308f * lms.x - 2.50645211865627f * lms.y + 0.0698454243231915f * lms.z,
        -0.79132955559893f * lms.x + 1.98360045179229f * lms.y - 0.1922708961933620f * lms.z,
        -0.02594989969059f * lms.x - 0.09891371471172f * lms.y + 1.1248636144023100f * lms.z);
}

R3D_INLINE float3 tonemap_gt7(float3 rgb) {
    rgb = max(rgb, float3(0.0f));
    const float target_ucs_i = gt7_rgb_to_ucs(float3(kGt7Target)).x;
    float3 ucs = gt7_rgb_to_ucs(rgb);
    float3 skewed = float3(gt7_curve(rgb.r), gt7_curve(rgb.g), gt7_curve(rgb.b));
    float3 skewed_ucs = gt7_rgb_to_ucs(skewed);
    float chroma_scale = 1.0f - gt7_smoothstep(ucs.x / max(target_ucs_i, 1e-6f), 0.98f, 1.16f);
    float3 scaled = gt7_ucs_to_rgb(float3(skewed_ucs.x, ucs.y * chroma_scale, ucs.z * chroma_scale));
    float3 blended = 0.4f * skewed + 0.6f * scaled;
    return kGt7SdrCorr * min(blended, float3(kGt7Target));
}

R3D_INLINE float3 tonemap_aces_fitted(float3 color) {
    const float3x3 aces_in = float3x3(
        float3(0.59719f, 0.07600f, 0.02840f),
        float3(0.35458f, 0.90834f, 0.13383f),
        float3(0.04823f, 0.01566f, 0.83777f)
    );
    const float3x3 aces_out = float3x3(
        float3( 1.60475f, -0.10208f, -0.00327f),
        float3(-0.53108f,  1.10813f, -0.07276f),
        float3(-0.07367f, -0.00605f,  1.07602f)
    );
    float3 v = aces_in * max(color, float3(0.0f));
    float3 a = v * (v + 0.0245786f) - 0.000090537f;
    float3 b = v * (0.983729f * v + 0.4329510f) + 0.238081f;
    return clamp(aces_out * (a / b), float3(0.0f), float3(1.0f));
}

R3D_INLINE float3 tonemap_hejl_filmic(float3 color) {
    float3 x = max(float3(0.0f), color - 0.004f);
    float3 srgb_gamma = (x * (6.2f * x + 0.5f)) / (x * (6.2f * x + 1.7f) + 0.06f);
    return srgb_to_linear(clamp(srgb_gamma, float3(0.0f), float3(1.0f)));
}

R3D_INLINE float3 evaluate_tonemapper_to_rec709(
    uint     mode,
    float3   work_rec2020,
    float3x3 rec2020_to_rec709
) {
    if (mode == kToneMapperAgXNeutral)  { return rec2020_to_rec709 * tonemap_agx(work_rec2020, false); }
    if (mode == kToneMapperPBRNeutral)  { return tonemap_pbr_neutral(max(rec2020_to_rec709 * work_rec2020, float3(0.0f))); }
    if (mode == kToneMapperGT7Uchimura) { return rec2020_to_rec709 * tonemap_gt7(work_rec2020); }
    if (mode == kToneMapperACESFitted)  { return tonemap_aces_fitted(max(rec2020_to_rec709 * work_rec2020, float3(0.0f))); }
    if (mode == kToneMapperHejlFilmic)  { return tonemap_hejl_filmic(max(rec2020_to_rec709 * work_rec2020, float3(0.0f))); }
    return rec2020_to_rec709 * tonemap_agx(work_rec2020, true);
}

/// Complete shared post-tonemap evaluation producing linear Rec.709 RGB + alpha for hardware sRGB output.
R3D_INLINE float4 evaluate_post_tonemap_shared(
    R3D_CREF(FrameUniforms)  frame,
    R3D_TEX2D_PARAM(scene_hdr),
    R3D_TEX2D_PARAM(bloom_tex),
    R3D_TEX2D_PARAM(dof_tex),
    R3D_TEX2D_PARAM(velocity_tex),
    R3D_SAMPLER_PARAM(linear_clamp),
    float2                   uv,
    float2                   frag_xy,
    float2                   hdr_inv
) {
    uint post_flags = frame.post_flags_and_counts.x;
    uint debug_mode = frame.light_count_shadow_count_debug_mode_flags.z;

    if (debug_mode == kDebugViewScreenVelocity) {
        float2 vel = R3D_SAMPLE_2D(velocity_tex, linear_clamp, uv).rg;
        float2 vel_px = vel * frame.viewport_size_inv.xy;
        float3 vis = clamp(
            float3(abs(vel_px.x) * 0.12f, abs(vel_px.y) * 0.12f, length(vel_px) * 0.06f),
            float3(0.0f),
            float3(1.0f)
        );
        return float4(vis, 1.0f);
    }

    float2 out_uv_step = float2(max(abs(r3d_dfdx(uv.x)), hdr_inv.x), max(abs(r3d_dfdy(uv.y)), hdr_inv.y));
    float ssaa_ratio = max(abs(r3d_dfdx(uv.x)) / hdr_inv.x, abs(r3d_dfdy(uv.y)) / hdr_inv.y);

    float4 base_sample;
    if (ssaa_ratio > 1.05f) {
        float2 q = float2(abs(r3d_dfdx(uv.x)), abs(r3d_dfdy(uv.y))) * 0.25f;
        float4 s0 = R3D_SAMPLE_2D(scene_hdr, linear_clamp, uv + float2(-q.x, -q.y));
        float4 s1 = R3D_SAMPLE_2D(scene_hdr, linear_clamp, uv + float2( q.x, -q.y));
        float4 s2 = R3D_SAMPLE_2D(scene_hdr, linear_clamp, uv + float2(-q.x,  q.y));
        float4 s3 = R3D_SAMPLE_2D(scene_hdr, linear_clamp, uv + float2( q.x,  q.y));
        base_sample = (s0 + s1 + s2 + s3) * 0.25f;
    } else {
        base_sample = R3D_SAMPLE_2D(scene_hdr, linear_clamp, uv);
    }
    float3 hdr = base_sample.rgb;
    float out_alpha = ((post_flags & kPostFlagPremultipliedOut) != 0u) ? clamp(base_sample.a, 0.0f, 1.0f) : 1.0f;

    if (debug_mode == kDebugViewOverdraw) {
        float layers = hdr.r * 8.0f;
        float3 heat = float3(0.0f);
        if (layers > 0.05f) {
            float t = clamp((layers - 1.0f) / 4.0f, 0.0f, 1.0f);
            float3 c1 = srgb_to_linear(float3(0.12f, 0.45f, 0.95f));
            float3 c2 = srgb_to_linear(float3(0.18f, 0.88f, 0.42f));
            float3 c3 = srgb_to_linear(float3(0.98f, 0.82f, 0.14f));
            float3 c4 = srgb_to_linear(float3(0.98f, 0.18f, 0.12f));
            if (t < 0.333f) {
                heat = mix(c1, c2, t * 3.0f);
            } else if (t < 0.666f) {
                heat = mix(c2, c3, (t - 0.333f) * 3.0f);
            } else {
                heat = mix(c3, c4, (t - 0.666f) * 3.0f);
            }
        }
        return float4(clamp(heat, float3(0.0f), float3(1.0f)), out_alpha);
    }

    if (debug_mode == kDebugViewXRay) {
        float3 x_hdr = max(hdr, float3(0.0f));
        float3 x_mapped = x_hdr / (float3(1.0f) + x_hdr * 0.85f);
        return float4(clamp(x_mapped, float3(0.0f), float3(1.0f)), out_alpha);
    }

    bool is_non_hdr_debug = (debug_mode == kDebugViewAlbedo)
        || (debug_mode == kDebugViewWorldNormal)
        || (debug_mode == kDebugViewRoughnessMetallic)
        || (debug_mode == kDebugViewAO)
        || (debug_mode == kDebugViewSsrConfidence)
        || (debug_mode == kDebugViewShadow)
        || (debug_mode == kDebugViewSubsurfaceMask)
        || (debug_mode == kDebugViewFiberGeometry)
        || (debug_mode == kDebugViewFiberFlatUnlit)
        || (debug_mode == kDebugViewFiberCoverage)
        || (debug_mode == kDebugViewFiberStrandId)
        || (debug_mode == kDebugViewLinearDepth)
        || (debug_mode == kDebugViewWireframe)
        || (debug_mode == kDebugViewPointCloud);
    if (is_non_hdr_debug) {
        return float4(clamp(hdr, float3(0.0f), float3(1.0f)), out_alpha);
    }

    if ((post_flags & kPostFlagSpatialAA) != 0u) {
        hdr = apply_spatial_edge_aa_2d(scene_hdr, linear_clamp, uv, hdr_inv);
    }

    if ((post_flags & kPostFlagDoF) != 0u) {
        float4 dof_s = R3D_SAMPLE_2D(dof_tex, linear_clamp, uv);
        hdr = mix(hdr, dof_s.rgb, clamp(dof_s.a, 0.0f, 1.0f));
    }

    float cas_sharp = clamp(frame.post_params1.y, 0.0f, 1.0f);
    if ((post_flags & kPostFlagCAS) != 0u && cas_sharp > 0.005f) {
        hdr = apply_cas_sharpening_2d(scene_hdr, linear_clamp, uv, out_uv_step, hdr, cas_sharp);
    }

    float bloom_strength = clamp(frame.post_params0.w, 0.0f, 0.35f);
    if (debug_mode == kDebugViewFinal && (post_flags & kPostFlagBloom) != 0u && bloom_strength > 0.0005f) {
        R3D_CONSTEXPR float kBloomLevels = 5.0f;
        float3 bloom_rgb = max(R3D_SAMPLE_2D(bloom_tex, linear_clamp, uv).rgb, float3(0.0f));
        hdr += bloom_rgb * (bloom_strength / kBloomLevels);
    }

    float exposure_ev = clamp(frame.post_params0.x, -4.0f, 4.0f);
    hdr = max(hdr * exp2(exposure_ev), float3(0.0f));

    const float3x3 rec709_to_rec2020 = float3x3(
        float3(0.6274040f, 0.0690970f, 0.0163916f),
        float3(0.3292820f, 0.9195400f, 0.0880132f),
        float3(0.0433136f, 0.0113612f, 0.8955950f));
    const float3x3 rec2020_to_rec709 = float3x3(
        float3( 1.6604910f, -0.1245505f, -0.0181508f),
        float3(-0.5876411f,  1.1328999f, -0.1005789f),
        float3(-0.0728499f, -0.0083494f,  1.1187297f));
    const float3 kLumRec2020 = float3(0.2627002f, 0.6779981f, 0.0593017f);

    float3 work = max(rec709_to_rec2020 * hdr, float3(0.0f));
    float contrast = clamp(frame.post_params0.y, 0.5f, 2.0f);
    float saturation = clamp(frame.post_params0.z, 0.0f, 2.0f);
    if (abs(contrast - 1.0f) > 1e-4f) {
        const float kMidGray = 0.18f;
        work = kMidGray * pow(max(work / kMidGray, float3(0.0f)), float3(contrast));
    }
    if (abs(saturation - 1.0f) > 1e-4f) {
        float luma = dot(work, kLumRec2020);
        work = max(mix(float3(luma), work, saturation), float3(0.0f));
    }

    uint tm_id = uint(frame.post_params1.x + 0.5f);
    float3 ldr_linear;
    if ((post_flags & kPostFlagLuminanceScaling) != 0u) {
        float lum_in = dot(work, kLumRec2020);
        float lum_out = clamp(luminance_rec709(evaluate_tonemapper_to_rec709(tm_id, float3(lum_in), rec2020_to_rec709)), 0.0f, 1.0f);
        float peak = max(work.r, max(work.g, work.b));
        float3 chroma_ratio = max(work / max(peak, 1e-20f), float3(0.0f));
        float chroma_ratio_lum = dot(chroma_ratio, kLumRec2020);
        float3 max_reserves = float3(1.0f) - chroma_ratio;
        float max_reserves_lum = dot(max_reserves, kLumRec2020);
        float lum_diff = max(lum_out - chroma_ratio_lum, 0.0f);
        float scaled_lum_diff = lum_diff / max(max_reserves_lum, 1e-20f);
        float chroma_scale = (lum_out - lum_diff) / max(chroma_ratio_lum, 1e-20f);
        float3 mapped = chroma_scale * chroma_ratio + scaled_lum_diff * max_reserves;
        ldr_linear = rec2020_to_rec709 * mapped;
    } else {
        ldr_linear = evaluate_tonemapper_to_rec709(tm_id, work, rec2020_to_rec709);
    }

    if ((post_flags & kPostFlagGamutMapping) != 0u) {
        float luma = clamp(luminance_rec709(ldr_linear), 0.0f, 1.0f);
        float min_c = min(ldr_linear.r, min(ldr_linear.g, ldr_linear.b));
        float max_c = max(ldr_linear.r, max(ldr_linear.g, ldr_linear.b));
        float t = 1.0f;
        if (min_c < 0.0f) {
            t = min(t, luma / max(luma - min_c, 1e-6f));
        }
        if (max_c > 1.0f) {
            t = min(t, (1.0f - luma) / max(max_c - luma, 1e-6f));
        }
        ldr_linear = mix(float3(luma), ldr_linear, clamp(t, 0.0f, 1.0f));
    }

    if ((post_flags & kPostFlagVignette) != 0u) {
        float midpoint = clamp(frame.post_params1.w, 0.1f, 0.95f);
        float feather = clamp(frame.post_params2.w, 0.05f, 1.0f);
        float roundness = clamp(frame.post_params3.w, 0.1f, 1.0f);
        float aspect = max(frame.camera_near_far_aspect_focus.z, 0.1f);

        float2 centered = (uv - 0.5f) * 2.0f;
        centered.x *= mix(1.0f, aspect, roundness);
        float r = length(centered);
        float vig = 1.0f - smoothstep(midpoint, midpoint + feather, r);
        ldr_linear *= clamp(vig, 0.0f, 1.0f);
    }

    if ((post_flags & kPostFlagDither) != 0u) {
        float n1 = interleaved_gradient_noise(frag_xy, frame.env_params.w);
        float n2 = interleaved_gradient_noise(frag_xy + float2(17.0f, 31.0f), frame.env_params.w + 1.0f);
        float tri = (n1 + n2) - 1.0f;
        float3 srgb_dithered = clamp(linear_to_srgb(ldr_linear) + tri * (0.5f / 255.0f), float3(0.0f), float3(1.0f));
        ldr_linear = srgb_to_linear(srgb_dithered);
    }

    return float4(clamp(ldr_linear, float3(0.0f), float3(1.0f)), out_alpha);
}

#endif // PRIMAT_RENDER3D_TONEMAP_SHARED_H
