// PRI'MAT Native Metal 3.1 IBL & Skin LUT Compute Bake Kernels (Single-Source Shared Math)

#include "surface_models_shared.h"
#include "tonemap_shared.h"

kernel void cs_bake_studio_cubemap(
    constant IblBakeParams&               params        [[buffer(0)]],
    texture2d_array<float, access::write> dst_cube_mip0 [[texture(0)]],
    uint3                                 gid           [[thread_position_in_grid]]
) {
    uint sz = params.dims_mip_samples.x;
    if (gid.x >= sz || gid.y >= sz || gid.z >= 6u) {
        return;
    }

    float inv_sz = 1.0f / float(max(sz, 1u));
    float u = ((float(gid.x) + 0.5f) * inv_sz) * 2.0f - 1.0f;
    float v = ((float(gid.y) + 0.5f) * inv_sz) * 2.0f - 1.0f;
    float3 dir = cubemap_face_dir(gid.z, u, v);

    float3 rad = eval_studio_hdr_radiance(dir, 0.0f);
    dst_cube_mip0.write(float4(rad, 1.0f), gid.xy, gid.z);
}

kernel void cs_equirect_to_cubemap(
    constant IblBakeParams&               params        [[buffer(0)]],
    texture2d<float, access::sample>      src_equirect  [[texture(0)]],
    texture2d_array<float, access::write> dst_cube_mip0 [[texture(1)]],
    sampler                               linear_clamp  [[sampler(0)]],
    uint3                                 gid           [[thread_position_in_grid]]
) {
    uint sz = params.dims_mip_samples.x;
    if (gid.x >= sz || gid.y >= sz || gid.z >= 6u) {
        return;
    }

    float inv_sz = 1.0f / float(max(sz, 1u));
    float u = ((float(gid.x) + 0.5f) * inv_sz) * 2.0f - 1.0f;
    float v = ((float(gid.y) + 0.5f) * inv_sz) * 2.0f - 1.0f;
    float3 dir = cubemap_face_dir(gid.z, u, v);

    float phi = r3d_atan2(dir.z, dir.x);
    float eq_u = fract(phi * (1.0f / kTwoPi) + 0.5f);
    float eq_v = clamp(acos(clamp(dir.y, -1.0f, 1.0f)) * kInvPi, 0.0f, 1.0f);

    float3 rad = max(src_equirect.sample(linear_clamp, float2(eq_u, eq_v), level(0.0f)).rgb, float3(0.0f));
    dst_cube_mip0.write(float4(rad, 1.0f), gid.xy, gid.z);
}

kernel void cs_prefilter_ggx_cubemap(
    constant IblBakeParams&               params       [[buffer(0)]],
    texturecube<float, access::sample>    src_env      [[texture(0)]],
    texture2d_array<float, access::write> dst_mip      [[texture(1)]],
    sampler                               linear_clamp [[sampler(0)]],
    uint3                                 gid          [[thread_position_in_grid]]
) {
    uint sz = params.dims_mip_samples.x;
    if (gid.x >= sz || gid.y >= sz || gid.z >= 6u) {
        return;
    }

    float inv_sz = 1.0f / float(max(sz, 1u));
    float u = ((float(gid.x) + 0.5f) * inv_sz) * 2.0f - 1.0f;
    float v = ((float(gid.y) + 0.5f) * inv_sz) * 2.0f - 1.0f;
    float3 N = cubemap_face_dir(gid.z, u, v);
    float3 V = N;

    float roughness = clamp(params.roughness_and_sss.x, 0.0f, 1.0f);
    if (roughness <= 0.001f) {
        float3 c0 = src_env.sample(linear_clamp, N, level(0.0f)).rgb;
        dst_mip.write(float4(c0, 1.0f), gid.xy, gid.z);
        return;
    }

    float alpha = perceptual_to_alpha(roughness);
    uint sample_count = max(params.dims_mip_samples.w, 128u);
    float src_res = float(max(src_env.get_width(), 64u));
    float sa_texel = (4.0f * kPi) / (6.0f * src_res * src_res);

    float3 accum = float3(0.0f);
    float weight_sum = 0.0f;

    for (uint i = 0u; i < sample_count; ++i) {
        float2 xi = hammersley_2d(i, sample_count);
        float3 H = importance_sample_ggx(xi, N, alpha);
        float VoH = max(dot(V, H), 0.0f);
        float3 L = safe_norm3(2.0f * VoH * H - V, N);
        float NoL = dot(N, L);
        if (NoL > 0.0f) {
            float NoH = max(dot(N, H), 0.0f);
            float D = D_GGX(NoH, alpha);
            float pdf = max((D * NoH) / max(4.0f * VoH, 1e-5f), 1e-6f);
            float sa_sample = 1.0f / (float(sample_count) * pdf);
            float src_lod = max(0.5f * log2(max(sa_sample / sa_texel, 1e-6f)), 0.0f);

            float3 sample_rad = src_env.sample(linear_clamp, L, level(src_lod)).rgb;
            accum += sample_rad * NoL;
            weight_sum += NoL;
        }
    }

    float3 result = (weight_sum > 1e-6f) ? (accum / weight_sum) : src_env.sample(linear_clamp, N, level(0.0f)).rgb;
    dst_mip.write(float4(result, 1.0f), gid.xy, gid.z);
}

kernel void cs_bake_dfg_lut(
    constant IblBakeParams&         params  [[buffer(0)]],
    texture2d<float, access::write> dst_dfg [[texture(0)]],
    uint2                           gid     [[thread_position_in_grid]]
) {
    uint sz = params.dims_mip_samples.x;
    if (gid.x >= sz || gid.y >= sz) {
        return;
    }

    float inv_sz = 1.0f / float(max(sz, 1u));
    float NoV = clamp((float(gid.x) + 0.5f) * inv_sz, 1e-4f, 1.0f);
    float perceptual_roughness = clamp((float(gid.y) + 0.5f) * inv_sz, 0.05f, 1.0f);
    float alpha = perceptual_to_alpha(perceptual_roughness);

    float3 V = float3(sqrt(max(1.0f - NoV * NoV, 0.0f)), 0.0f, NoV);
    float3 N = float3(0.0f, 0.0f, 1.0f);

    uint sample_count = max(params.dims_mip_samples.w, 256u);
    float sum_b = 0.0f;
    float sum_e = 0.0f;

    for (uint i = 0u; i < sample_count; ++i) {
        float2 xi = hammersley_2d(i, sample_count);
        float3 H = importance_sample_ggx(xi, N, alpha);
        float VoH = max(dot(V, H), 0.0f);
        float3 L = safe_norm3(2.0f * VoH * H - V, N);
        float NoL = L.z;
        float NoH = max(H.z, 1e-5f);

        if (NoL > 0.0f) {
            float Vis = V_SmithGGXCorrelated(NoV, NoL, alpha);
            float G_vis = min(4.0f * NoL * VoH * Vis / NoH, 4.0f);
            float om = clamp(1.0f - VoH, 0.0f, 1.0f);
            float om2 = om * om;
            float Fc = om2 * om2 * om;

            sum_b += Fc * G_vis;
            sum_e += G_vis;
        }
    }

    float inv_n = 1.0f / float(sample_count);
    float out_b = clamp(sum_b * inv_n, 0.0f, 1.0f);
    float out_e = clamp(sum_e * inv_n, 1e-4f, 1.0f);
    dst_dfg.write(float4(out_b, out_e, 0.0f, 1.0f), gid);
}

kernel void cs_bake_skin_sss_lut(
    constant IblBakeParams&         params      [[buffer(0)]],
    texture2d<float, access::write> dst_sss_lut [[texture(0)]],
    uint2                           gid         [[thread_position_in_grid]]
) {
    uint sz = params.dims_mip_samples.x;
    if (gid.x >= sz || gid.y >= sz) {
        return;
    }

    float inv_sz = 1.0f / float(max(sz, 1u));
    float u = (float(gid.x) + 0.5f) * inv_sz;
    float v = (float(gid.y) + 0.5f) * inv_sz;

    float cos_theta = clamp(u * 2.0f - 1.0f, -1.0f, 1.0f);
    float theta = acos(cos_theta);

    float max_inv_r = (params.roughness_and_sss.y > 1.0f) ? params.roughness_and_sss.y : 125.0f;
    float inv_r = max(v * max_inv_r, 0.1f);
    float sphere_r = 1.0f / inv_r;

    float sss_scale = (params.roughness_and_sss.z > 0.05f) ? params.roughness_and_sss.z : 1.0f;
    float3 d_rgb = float3(0.00367f, 0.00137f, 0.00068f) * sss_scale;

    constexpr uint kSteps = 256u;
    float dx = kTwoPi / float(kSteps);

    float3 num = float3(0.0f);
    float3 den = float3(0.0f);

    for (uint i = 0u; i < kSteps; ++i) {
        float x = -kPi + (float(i) + 0.5f) * dx;
        float s = abs(x) * sphere_r;
        float3 w = 0.25f * exp(-s / d_rgb) + 0.75f * exp(-s / (3.0f * d_rgb));
        float irrad = max(cos(theta + x), 0.0f);
        num += w * irrad;
        den += w;
    }

    float3 wrapped_diffuse = clamp(num / max(den, float3(1e-6f)), float3(0.0f), float3(1.0f));
    dst_sss_lut.write(float4(wrapped_diffuse, max(cos_theta, 0.0f)), gid);
}
