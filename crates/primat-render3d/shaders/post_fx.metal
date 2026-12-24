// PRI'MAT Native Metal 3.1 Screen-Space Effects, Temporal AA, Bloom, DoF & Post-Tonemap Shaders
// Built on single-source `tonemap_shared.h` & `brdf_shared.h`.

#include "tonemap_shared.h"

// ============================================================================
// 1. Hierarchical Depth Pyramid (Reversed-Z: .r = min/farthest, .g = max/nearest)
// ============================================================================

kernel void cs_hiz_init(
    depth2d<float, access::read>    src_depth    [[texture(0)]],
    texture2d<float, access::write> dst_hiz_mip0 [[texture(1)]],
    uint2                           gid          [[thread_position_in_grid]]
) {
    uint w = dst_hiz_mip0.get_width();
    uint h = dst_hiz_mip0.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    float d = src_depth.read(gid);
    dst_hiz_mip0.write(float4(d, d, 0.0f, 0.0f), gid);
}

kernel void cs_hiz_downsample(
    constant HiZParams&             params  [[buffer(0)]],
    texture2d<float, access::read>  src_hiz [[texture(0)]],
    texture2d<float, access::write> dst_hiz [[texture(1)]],
    uint2                           gid     [[thread_position_in_grid]]
) {
    uint dst_w = params.src_dst_dims.z;
    uint dst_h = params.src_dst_dims.w;
    if (gid.x >= dst_w || gid.y >= dst_h) {
        return;
    }

    uint src_w = params.src_dst_dims.x;
    uint src_h = params.src_dst_dims.y;
    uint2 base = gid * 2u;
    uint2 max_c = uint2(max(src_w, 1u) - 1u, max(src_h, 1u) - 1u);

    float2 d00 = src_hiz.read(min(base + uint2(0u, 0u), max_c)).rg;
    float2 d10 = src_hiz.read(min(base + uint2(1u, 0u), max_c)).rg;
    float2 d01 = src_hiz.read(min(base + uint2(0u, 1u), max_c)).rg;
    float2 d11 = src_hiz.read(min(base + uint2(1u, 1u), max_c)).rg;

    float min_z = min(min(d00.x, d10.x), min(d01.x, d11.x));
    float max_z = max(max(d00.y, d10.y), max(d01.y, d11.y));

    bool odd_x = ((src_w & 1u) != 0u) && (gid.x + 1u == dst_w) && (base.x + 2u < src_w);
    bool odd_y = ((src_h & 1u) != 0u) && (gid.y + 1u == dst_h) && (base.y + 2u < src_h);
    if (odd_x) {
        float2 e0 = src_hiz.read(min(base + uint2(2u, 0u), max_c)).rg;
        float2 e1 = src_hiz.read(min(base + uint2(2u, 1u), max_c)).rg;
        min_z = min(min_z, min(e0.x, e1.x));
        max_z = max(max_z, max(e0.y, e1.y));
    }
    if (odd_y) {
        float2 e0 = src_hiz.read(min(base + uint2(0u, 2u), max_c)).rg;
        float2 e1 = src_hiz.read(min(base + uint2(1u, 2u), max_c)).rg;
        min_z = min(min_z, min(e0.x, e1.x));
        max_z = max(max_z, max(e0.y, e1.y));
    }
    if (odd_x && odd_y) {
        float2 ec = src_hiz.read(min(base + uint2(2u, 2u), max_c)).rg;
        min_z = min(min_z, ec.x);
        max_z = max(max_z, ec.y);
    }

    dst_hiz.write(float4(min_z, max_z, 0.0f, 0.0f), gid);
}

// ============================================================================
// 2. Ground-Truth Ambient Occlusion (GTAO) + Bilateral Upsample & Contact Shadows
// ============================================================================

kernel void cs_gtao(
    constant FrameUniforms&          frame            [[buffer(0)]],
    depth2d<float, access::sample>   depth_tex        [[texture(0)]],
    texture2d<float, access::sample> normal_rough_tex [[texture(1)]],
    texture2d<float, access::write>  dst_ao           [[texture(2)]],
    sampler                          linear_clamp     [[sampler(0)]],
    uint2                            gid              [[thread_position_in_grid]]
) {
    uint dst_w = dst_ao.get_width();
    uint dst_h = dst_ao.get_height();
    if (gid.x >= dst_w || gid.y >= dst_h) {
        return;
    }

    float2 inv_dst = float2(1.0f / float(max(dst_w, 1u)), 1.0f / float(max(dst_h, 1u)));
    float2 uv = (float2(gid) + 0.5f) * inv_dst;

    float depth_c = depth_tex.sample(linear_clamp, uv);
    if (depth_c <= 1e-6f) {
        dst_ao.write(float4(1.0f, frame.camera_near_far_aspect_focus.y, 0.5f, 0.5f), gid);
        return;
    }

    bool is_ortho = is_ortho_projection(frame);
    float3 pos_v = reconstruct_view_pos(uv, depth_c, frame);
    float lin_z = max(-pos_v.z, 0.01f);
    float3 V = is_ortho ? float3(0.0f, 0.0f, 1.0f) : safe_norm3(-pos_v, float3(0.0f, 0.0f, 1.0f));

    float3 n_world = safe_norm3(normal_rough_tex.sample(linear_clamp, uv).xyz * 2.0f - 1.0f, float3(0.0f, 1.0f, 0.0f));
    float3 N = safe_norm3((frame.view_mat * float4(n_world, 0.0f)).xyz, float3(0.0f, 0.0f, 1.0f));

    float ao_radius = clamp(frame.ao_ssr_params.x, 0.03f, 1.50f);
    float ao_intensity = clamp(frame.ao_ssr_params.y, 0.0f, 3.0f);

    uint packed = frame.post_flags_and_counts.z;
    uint slice_count = clamp(packed & 0xFFFFu, 4u, 8u);
    uint step_count  = clamp((packed >> 16u) & 0xFFFFu, 3u, 6u);
    if (packed == 0u) {
        slice_count = 6u;
        step_count = 4u;
    }

    float proj_scale = abs(frame.proj_mat[1][1]) * float(dst_h) * 0.5f;
    float depth_div = is_ortho ? 1.0f : max(lin_z, 0.05f);
    float screen_radius_px = clamp((ao_radius * proj_scale) / depth_div, 3.0f, 64.0f);
    float inv_radius2 = 1.0f / max(ao_radius * ao_radius, 1e-4f);

    float noise_dir = interleaved_gradient_noise(float2(gid), frame.env_params.w);
    float noise_step = fract(noise_dir * 7.238917f + 0.371f);

    float visibility_sum = 0.0f;
    float3 bent_v = float3(0.0f);

    for (uint s = 0u; s < slice_count; ++s) {
        float phi = ((float(s) + noise_dir) / float(slice_count)) * kPi;
        float2 omega = float2(cos(phi), sin(phi));
        float3 dir_v = float3(omega.x, -omega.y, 0.0f);

        float3 ortho_dir = dir_v - V * dot(dir_v, V);
        float3 axis = safe_norm3(cross(dir_v, V), float3(0.0f, 1.0f, 0.0f));
        float3 proj_n = N - axis * dot(N, axis);
        float proj_n_len = max(length(proj_n), 1e-4f);
        float cos_n = clamp(dot(proj_n, V) / proj_n_len, -1.0f, 1.0f);
        float sgn = (dot(ortho_dir, proj_n) >= 0.0f) ? 1.0f : -1.0f;
        float n_angle = sgn * acos(cos_n);

        float c1 = -1.0f;
        float c2 = -1.0f;

        for (uint st = 0u; st < step_count; ++st) {
            float t = (float(st) + 0.15f + 0.85f * noise_step) / float(step_count);
            float step_px = max(1.0f, t * t * screen_radius_px);
            float2 duv = omega * (step_px * inv_dst);

            float2 uv1 = uv + duv;
            if (uv1.x > 0.001f && uv1.x < 0.999f && uv1.y > 0.001f && uv1.y < 0.999f) {
                float d1 = depth_tex.sample(linear_clamp, uv1);
                if (d1 > 1e-6f) {
                    float3 p1 = reconstruct_view_pos(uv1, d1, frame);
                    float3 h_vec = p1 - pos_v;
                    float dist2 = dot(h_vec, h_vec);
                    float falloff = clamp(1.0f - dist2 * inv_radius2, 0.0f, 1.0f);
                    float cos_h = dot(h_vec * r3d_rsqrt(max(dist2, 1e-8f)), V);
                    c1 = max(c1, mix(-1.0f, cos_h, falloff));
                }
            }

            float2 uv2 = uv - duv;
            if (uv2.x > 0.001f && uv2.x < 0.999f && uv2.y > 0.001f && uv2.y < 0.999f) {
                float d2 = depth_tex.sample(linear_clamp, uv2);
                if (d2 > 1e-6f) {
                    float3 p2 = reconstruct_view_pos(uv2, d2, frame);
                    float3 h_vec = p2 - pos_v;
                    float dist2 = dot(h_vec, h_vec);
                    float falloff = clamp(1.0f - dist2 * inv_radius2, 0.0f, 1.0f);
                    float cos_h = dot(h_vec * r3d_rsqrt(max(dist2, 1e-8f)), V);
                    c2 = max(c2, mix(-1.0f, cos_h, falloff));
                }
            }
        }

        float h_neg = n_angle + max(-acos(clamp(c2, -1.0f, 1.0f)) - n_angle, -kHalfPi);
        float h_pos = n_angle + min( acos(clamp(c1, -1.0f, 1.0f)) - n_angle,  kHalfPi);

        visibility_sum += proj_n_len * gtao_integrate_arc(h_neg, h_pos, n_angle);

        float bent_angle = 0.5f * (h_neg + h_pos);
        float3 slice_t = safe_norm3(ortho_dir, float3(1.0f, 0.0f, 0.0f));
        bent_v += (V * cos(bent_angle) + slice_t * sin(bent_angle)) * proj_n_len;
    }

    float raw_vis = clamp(visibility_sum / float(slice_count), 0.0f, 1.0f);
    float ao = clamp(pow(max(raw_vis, 1e-4f), max(ao_intensity, 0.01f)), 0.0f, 1.0f);

    float3 bent_n_view = safe_norm3(bent_v, N);
    float3 T_v;
    float3 B_v;
    build_orthonormal_basis(N, T_v, B_v);
    float2 bent_local_xy = clamp(float2(dot(bent_n_view, T_v), dot(bent_n_view, B_v)), float2(-1.0f), float2(1.0f));

    dst_ao.write(float4(ao, lin_z, bent_local_xy.x * 0.5f + 0.5f, bent_local_xy.y * 0.5f + 0.5f), gid);
}

kernel void cs_gtao_upsample(
    constant FrameUniforms&          frame             [[buffer(0)]],
    texture2d<float, access::sample> src_ao            [[texture(0)]],
    depth2d<float, access::sample>   full_depth        [[texture(1)]],
    texture2d<float, access::sample> full_normal_rough [[texture(2)]],
    texture2d<float, access::write>  dst_ao_contact    [[texture(3)]],
    sampler                          linear_clamp      [[sampler(0)]],
    uint2                            gid               [[thread_position_in_grid]]
) {
    uint w = dst_ao_contact.get_width();
    uint h = dst_ao_contact.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    float2 inv_full = float2(1.0f / float(max(w, 1u)), 1.0f / float(max(h, 1u)));
    float2 uv = (float2(gid) + 0.5f) * inv_full;

    float depth_c = full_depth.sample(linear_clamp, uv);
    if (depth_c <= 1e-6f) {
        dst_ao_contact.write(float4(1.0f, 1.0f, 0.5f, 0.5f), gid);
        return;
    }

    bool is_ortho = is_ortho_projection(frame);
    float3 pos_v = reconstruct_view_pos(uv, depth_c, frame);
    float lin_z = max(-pos_v.z, 0.01f);
    float3 n_world = safe_norm3(full_normal_rough.sample(linear_clamp, uv).xyz * 2.0f - 1.0f, float3(0.0f, 1.0f, 0.0f));

    float2 src_inv = float2(1.0f / float(max(src_ao.get_width(), 1u)), 1.0f / float(max(src_ao.get_height(), 1u)));
    float ao_sum = 0.0f;
    float2 bent_sum = float2(0.0f);
    float w_sum = 0.0f;
    float ortho_half_h = 1.0f / max(abs(frame.proj_mat[1][1]), 0.1f);
    float depth_sigma = is_ortho ? max(0.008f, 0.02f * ortho_half_h) : max(0.008f, 0.03f * lin_z);

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float2 suv = clamp(uv + float2(float(dx), float(dy)) * src_inv, float2(0.001f), float2(0.999f));
            float4 s_ao = src_ao.sample(linear_clamp, suv);
            float3 s_n = safe_norm3(full_normal_rough.sample(linear_clamp, suv).xyz * 2.0f - 1.0f, n_world);

            float spatial_w = (dx == 0 && dy == 0) ? 1.0f : ((dx == 0 || dy == 0) ? 0.55f : 0.30f);
            float dz = abs(s_ao.g - lin_z) / depth_sigma;
            float depth_w = exp(-dz * dz);
            float norm_w = pow(max(dot(n_world, s_n), 0.0f), 6.0f);
            float weight = spatial_w * depth_w * norm_w + 1e-5f;

            ao_sum += s_ao.r * weight;
            bent_sum += s_ao.ba * weight;
            w_sum += weight;
        }
    }

    float final_ao = clamp(ao_sum / max(w_sum, 1e-5f), 0.0f, 1.0f);
    float2 final_bent = clamp(bent_sum / max(w_sum, 1e-5f), float2(0.0f), float2(1.0f));

    float contact_vis = 1.0f;
    if ((frame.light_count_shadow_count_debug_mode_flags.w & kFrameFlagHasContactShadows) != 0u) {
        float max_dist = clamp(frame.contact_ssr_params.x, 0.02f, 1.0f);
        float cs_intensity = clamp(frame.contact_ssr_params.y, 0.0f, 2.0f);
        uint steps = clamp(frame.post_flags_and_counts.w, 4u, 16u);
        if (steps == 0u) {
            steps = 8u;
        }

        float3 L_world = safe_norm3(frame.key_light_dir_shadow.xyz, float3(0.45f, 0.52f, 0.72f));
        float3 L_view = safe_norm3((frame.view_mat * float4(L_world, 0.0f)).xyz, float3(0.0f, 0.7f, 0.7f));
        float3 N_view = safe_norm3((frame.view_mat * float4(n_world, 0.0f)).xyz, float3(0.0f, 0.0f, 1.0f));

        if (dot(N_view, L_view) > 0.02f && cs_intensity > 0.01f) {
            float jitter = interleaved_gradient_noise(float2(gid), frame.env_params.w);
            float step_len = max_dist / float(steps);
            float contact_bias = is_ortho ? max(0.0025f, 0.004f * ortho_half_h) : max(0.0025f, 0.004f * lin_z);
            float3 ray_origin = pos_v + N_view * contact_bias;
            float thickness = clamp(max_dist * 0.28f, 0.012f, 0.14f);

            float occluded = 0.0f;
            for (uint s = 0u; s < steps; ++s) {
                float dist = (float(s) + 0.35f + 0.65f * jitter) * step_len;
                float3 sample_v = ray_origin + L_view * dist;
                float4 clip = frame.proj_mat * float4(sample_v, 1.0f);
                if (clip.w <= 1e-5f) {
                    break;
                }
                float2 suv = ndc_to_uv(clip.xy / clip.w);
                if (suv.x <= 0.002f || suv.x >= 0.998f || suv.y <= 0.002f || suv.y >= 0.998f) {
                    break;
                }
                float d_scene = full_depth.sample(linear_clamp, suv);
                if (d_scene <= 1e-6f) {
                    continue;
                }
                float scene_z = ndc_depth_to_linear_z(suv, d_scene, frame);
                float ray_z = -sample_v.z;
                float delta = ray_z - scene_z;
                if (delta > 0.0018f && delta < thickness) {
                    float fade = 1.0f - smoothstep(0.65f, 1.0f, dist / max_dist);
                    float edge = min(min(suv.x, 1.0f - suv.x), min(suv.y, 1.0f - suv.y));
                    float border = smoothstep(0.002f, 0.04f, edge);
                    occluded = max(occluded, fade * border);
                    if (occluded > 0.95f) {
                        break;
                    }
                }
            }
            contact_vis = clamp(1.0f - occluded * min(cs_intensity, 1.0f), 0.0f, 1.0f);
        }
    }

    dst_ao_contact.write(float4(final_ao, contact_vis, final_bent.x, final_bent.y), gid);
}

// ============================================================================
// 3. Screen-Space Reflections (SSR — Env-Specular-Only Replacement)
// ============================================================================

kernel void cs_ssr(
    constant FrameUniforms&          frame            [[buffer(0)]],
    texture2d<float, access::sample> opaque_hdr       [[texture(0)]],
    depth2d<float, access::sample>   depth_tex        [[texture(1)]],
    texture2d<float, access::sample> normal_rough_tex [[texture(2)]],
    texture2d<float, access::sample> hiz_tex          [[texture(3)]],
    texturecube<float>               ibl_cube         [[texture(4)]],
    texture2d<float, access::sample> dfg_lut          [[texture(5)]],
    texture2d<float, access::write>  dst_hdr          [[texture(6)]],
    sampler                          linear_clamp     [[sampler(0)]],
    uint2                            gid              [[thread_position_in_grid]]
) {
    uint w = dst_hdr.get_width();
    uint h = dst_hdr.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    float2 inv_res = float2(1.0f / float(max(w, 1u)), 1.0f / float(max(h, 1u)));
    float2 uv = (float2(gid) + 0.5f) * inv_res;
    bool ssr_conf_debug = (frame.light_count_shadow_count_debug_mode_flags.z == kDebugViewSsrConfidence);

    float4 base_hdr = opaque_hdr.sample(linear_clamp, uv);
    float depth_c = depth_tex.sample(linear_clamp, uv);
    if (depth_c <= 1e-6f) {
        dst_hdr.write(ssr_conf_debug ? float4(0.0f, 0.0f, 0.0f, 1.0f) : base_hdr, gid);
        return;
    }

    float4 nr = normal_rough_tex.sample(linear_clamp, uv);
    float roughness = clamp(nr.a, 0.04f, 1.0f);
    float rough_cutoff = (frame.contact_ssr_params.w > 0.05f) ? frame.contact_ssr_params.w : 0.55f;
    if (roughness >= rough_cutoff) {
        dst_hdr.write(ssr_conf_debug ? float4(0.0f, 0.0f, 0.0f, 1.0f) : base_hdr, gid);
        return;
    }

    bool is_ortho = is_ortho_projection(frame);
    float3 pos_v = reconstruct_view_pos(uv, depth_c, frame);
    float lin_z = max(-pos_v.z, 0.01f);
    float3 V_view = is_ortho ? float3(0.0f, 0.0f, 1.0f) : safe_norm3(-pos_v, float3(0.0f, 0.0f, 1.0f));
    float3 n_world = safe_norm3(nr.xyz * 2.0f - 1.0f, float3(0.0f, 1.0f, 0.0f));
    float3 N_view = safe_norm3((frame.view_mat * float4(n_world, 0.0f)).xyz, float3(0.0f, 0.0f, 1.0f));
    float3 R_view = reflect(-V_view, N_view);

    if (R_view.z > 0.25f) {
        dst_hdr.write(ssr_conf_debug ? float4(0.0f, 0.0f, 0.0f, 1.0f) : base_hdr, gid);
        return;
    }

    float max_dist = clamp(frame.ao_ssr_params.z, 0.2f, 8.0f);
    float thickness = clamp(frame.ao_ssr_params.w, 0.01f, 0.50f);
    float stride_px = clamp(frame.contact_ssr_params.z, 1.0f, 6.0f);

    float ortho_half_h = 1.0f / max(abs(frame.proj_mat[1][1]), 0.1f);
    float ssr_ray_bias = is_ortho ? max(0.004f, 0.006f * ortho_half_h) : max(0.004f, 0.006f * lin_z);
    float3 ray_start = pos_v + N_view * ssr_ray_bias;
    float jitter = interleaved_gradient_noise(float2(gid), frame.env_params.w);

    constexpr uint kMaxSteps = 32u;
    float step_m = max_dist / float(kMaxSteps);
    float3 prev_p = ray_start;
    bool hit = false;
    float2 hit_uv = float2(0.0f);
    float hit_dist = max_dist;
    float hit_thick_conf = 0.0f;

    for (uint i = 0u; i < kMaxSteps; ++i) {
        float t = (float(i) + 0.5f + 0.5f * jitter) * step_m * (0.75f + 0.25f * stride_px);
        if (t > max_dist) {
            break;
        }
        float3 curr_p = ray_start + R_view * t;
        if (curr_p.z >= -frame.camera_near_far_aspect_focus.x) {
            break;
        }
        float4 clip = frame.proj_mat * float4(curr_p, 1.0f);
        if (clip.w <= 1e-5f) {
            break;
        }
        float2 suv = ndc_to_uv(clip.xy / clip.w);
        if (suv.x <= 0.002f || suv.x >= 0.998f || suv.y <= 0.002f || suv.y >= 0.998f) {
            break;
        }

        float2 hiz1 = hiz_tex.sample(linear_clamp, suv, level(1.0f)).rg;
        float ray_ndc_z = clip.z / clip.w;
        if (hiz1.y < ray_ndc_z - 0.002f) {
            prev_p = curr_p;
            continue;
        }

        float d_scene = depth_tex.sample(linear_clamp, suv);
        if (d_scene > 1e-6f) {
            float scene_z = ndc_depth_to_linear_z(suv, d_scene, frame);
            float ray_z = -curr_p.z;
            float delta = ray_z - scene_z;
            if (delta > 0.0f && delta < thickness) {
                float3 lo = prev_p;
                float3 hi = curr_p;
                hit_uv = suv;
                for (uint r = 0u; r < 4u; ++r) {
                    float3 mid = 0.5f * (lo + hi);
                    float4 mclip = frame.proj_mat * float4(mid, 1.0f);
                    float2 muv = ndc_to_uv(mclip.xy / max(mclip.w, 1e-5f));
                    float md = depth_tex.sample(linear_clamp, clamp(muv, float2(0.001f), float2(0.999f)));
                    float mz = ndc_depth_to_linear_z(muv, md, frame);
                    if ((-mid.z) > mz) {
                        hi = mid;
                        hit_uv = muv;
                    } else {
                        lo = mid;
                    }
                }
                hit_dist = length(hi - ray_start);
                hit_thick_conf = clamp(1.0f - (delta / max(thickness, 1e-4f)), 0.0f, 1.0f);
                hit = true;
                break;
            }
        }
        prev_p = curr_p;
    }

    if (!hit) {
        dst_hdr.write(ssr_conf_debug ? float4(0.0f, 0.0f, 0.0f, 1.0f) : base_hdr, gid);
        return;
    }

    float2 border_v = min(hit_uv, float2(1.0f) - hit_uv);
    float edge_fade = smoothstep(0.005f, 0.09f, min(border_v.x, border_v.y));
    float rough_fade = 1.0f - smoothstep(rough_cutoff * 0.45f, rough_cutoff, roughness);
    float dist_fade = 1.0f - smoothstep(0.60f, 1.0f, hit_dist / max_dist);
    float dir_fade = 1.0f - smoothstep(-0.15f, 0.25f, R_view.z);
    float confidence = clamp(edge_fade * rough_fade * dist_fade * dir_fade * (0.4f + 0.6f * hit_thick_conf), 0.0f, 1.0f);

    if (ssr_conf_debug) {
        dst_hdr.write(float4(confidence, confidence * 0.85f, confidence * 0.25f, 1.0f), gid);
        return;
    }

    if (confidence <= 1e-4f) {
        dst_hdr.write(base_hdr, gid);
        return;
    }

    float3 world_pos = reconstruct_world_pos(uv, depth_c, frame);
    float3 V_world = camera_view_dir_world(frame, world_pos);
    float NoV = clamp(dot(n_world, V_world), 1e-4f, 1.0f);
    float2 dfg = dfg_lut.sample(linear_clamp, float2(NoV, roughness)).rg;
    float3 f0_est = float3(0.04f);
    float3 F_spec = mix(float3(dfg.x), float3(dfg.y), f0_est) * compute_energy_compensation(f0_est, dfg);

    float3 R_world = reflect(-V_world, n_world);
    float3 R_env = rotate_y(safe_norm3(mix(R_world, n_world, roughness * roughness * 0.25f), n_world), -frame.env_params.y);
    float max_mip = float(max(frame.post_flags_and_counts.y, 1u) - 1u);
    float ibl_scale = frame.env_params.x * frame.env_params.z;

    float3 env_spec = ibl_cube.sample(linear_clamp, R_env, level(roughness * max_mip)).rgb * F_spec * ibl_scale;
    float3 ssr_rad = min(opaque_hdr.sample(linear_clamp, hit_uv).rgb, float3(12.0f));
    float3 ssr_spec = ssr_rad * F_spec;

    float3 out_rgb = max(base_hdr.rgb + confidence * (ssr_spec - env_spec), float3(0.0f));
    dst_hdr.write(float4(out_rgb, base_hdr.a), gid);
}

// ============================================================================
// 4. 9-Tap Depth/Normal-Bilateral Christensen-Burley Separable SSS
// ============================================================================

kernel void cs_sss_separable(
    constant FrameUniforms&          frame            [[buffer(0)]],
    constant SssSeparableParams&     sss_params       [[buffer(1)]],
    texture2d<float, access::sample> src_diffuse_hdr  [[texture(0)]],
    depth2d<float, access::sample>   depth_tex        [[texture(1)]],
    texture2d<float, access::sample> normal_rough_tex [[texture(2)]],
    texture2d<float, access::sample> skin_mask_tex    [[texture(3)]],
    texture2d<float, access::write>  dst_diffuse_hdr  [[texture(4)]],
    sampler                          linear_clamp     [[sampler(0)]],
    uint2                            gid              [[thread_position_in_grid]]
) {
    uint w = dst_diffuse_hdr.get_width();
    uint h = dst_diffuse_hdr.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    float2 inv_res = sss_params.dir_and_inv_res.zw;
    float2 uv = (float2(gid) + 0.5f) * inv_res;
    float4 center_col = src_diffuse_hdr.sample(linear_clamp, uv);

    float skin_mask = skin_mask_tex.sample(linear_clamp, uv).r;
    float depth_c = depth_tex.sample(linear_clamp, uv);
    if (skin_mask <= 0.02f || depth_c <= 1e-6f) {
        dst_diffuse_hdr.write(center_col, gid);
        return;
    }

    bool is_ortho = is_ortho_projection(frame);
    float lin_z = ndc_depth_to_linear_z(uv, depth_c, frame);
    float3 n_c = safe_norm3(normal_rough_tex.sample(linear_clamp, uv).xyz * 2.0f - 1.0f, float3(0.0f, 1.0f, 0.0f));

    float width_m = clamp(sss_params.profile_params.x, 1.0f, 3.8f) * 0.001f;
    float max_px = clamp(sss_params.profile_params.y, 1.0f, 8.0f);
    float proj_scale = abs(frame.proj_mat[1][1]) * float(h) * 0.5f;
    float depth_div = is_ortho ? 1.0f : max(lin_z, 0.05f);
    float radius_px = clamp((width_m * proj_scale) / depth_div, 0.0f, max_px) * skin_mask;
    if (radius_px < 0.35f) {
        dst_diffuse_hdr.write(center_col, gid);
        return;
    }

    float depth_sigma = clamp(sss_params.profile_params.z, 0.0015f, 0.0045f);
    float norm_min = clamp(sss_params.profile_params.w, 0.55f, 0.96f);

    constexpr float kTapOffsets[9] = { -1.0f, -0.68f, -0.40f, -0.18f, 0.0f, 0.18f, 0.40f, 0.68f, 1.0f };
    float3 d_rgb = float3(1.0f, 0.373f, 0.185f);
    float2 step_uv = sss_params.dir_and_inv_res.xy * inv_res * radius_px;

    float center_luma = luminance_rec709(max(center_col.rgb, float3(0.0f)));
    float3 col_accum = float3(0.0f);
    float3 w_accum = float3(0.0f);

    for (uint i = 0u; i < 9u; ++i) {
        float off = kTapOffsets[i];
        float2 suv = clamp(uv + step_uv * off, float2(0.001f), float2(0.999f));

        float r_norm = abs(off) * 3.0f;
        float3 burley_w = (0.25f * exp(-r_norm / d_rgb) + 0.75f * exp(-r_norm / (3.0f * d_rgb)));
        if (i == 4u) {
            burley_w *= 1.35f;
        }

        float sd = depth_tex.sample(linear_clamp, suv);
        float smask = skin_mask_tex.sample(linear_clamp, suv).r;
        float3 sn = safe_norm3(normal_rough_tex.sample(linear_clamp, suv).xyz * 2.0f - 1.0f, n_c);
        float sz = ndc_depth_to_linear_z(suv, sd, frame);

        float dz = abs(sz - lin_z) / depth_sigma;
        float depth_gate = exp(-dz * dz) * step(1e-6f, sd);
        float norm_gate = smoothstep(norm_min * 0.85f, norm_min, dot(n_c, sn));

        float3 tap_col = (i == 4u) ? center_col.rgb : src_diffuse_hdr.sample(linear_clamp, suv).rgb;
        float tap_luma = luminance_rec709(max(tap_col, float3(0.0f)));
        float spec_guard = 1.0f / (1.0f + abs(tap_luma - center_luma) * 10.0f);
        float bilateral = (i == 4u) ? 1.0f : (depth_gate * norm_gate * spec_guard * step(0.10f, smask));

        float3 w_rgb = burley_w * bilateral;
        col_accum += tap_col * w_rgb;
        w_accum += w_rgb;
    }

    float3 blurred_rgb = col_accum / max(w_accum, float3(1e-5f));
    float blurred_luma = luminance_rec709(max(blurred_rgb, float3(0.0f)));
    float3 center_chroma = center_col.rgb - float3(center_luma);
    float3 blurred_chroma = blurred_rgb - float3(blurred_luma);
    float3 out_rgb = max(float3(center_luma) + mix(center_chroma, blurred_chroma, 0.72f), float3(0.0f));
    dst_diffuse_hdr.write(float4(out_rgb, center_col.a), gid);
}

// ============================================================================
// 5. 8-Sample Halton(2,3) Temporal Anti-Aliasing (TAA) Resolve
// ============================================================================

kernel void cs_taa(
    constant FrameUniforms&          frame             [[buffer(0)]],
    constant TaaParams&              taa               [[buffer(1)]],
    texture2d<float, access::sample> curr_hdr          [[texture(0)]],
    texture2d<float, access::sample> prev_history      [[texture(1)]],
    texture2d<float, access::sample> velocity_tex      [[texture(2)]],
    depth2d<float, access::sample>   curr_depth        [[texture(3)]],
    depth2d<float, access::sample>   prev_depth        [[texture(4)]],
    texture2d<float, access::sample> curr_normal_rough [[texture(5)]],
    texture2d<float, access::sample> prev_normal_rough [[texture(6)]],
    texture2d<float, access::write>  dst_history       [[texture(7)]],
    sampler                          linear_clamp      [[sampler(0)]],
    uint2                            gid               [[thread_position_in_grid]]
) {
    uint w = dst_history.get_width();
    uint h = dst_history.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    float2 tex_size = float2(float(w), float(h));
    float2 inv_res = taa.inv_res_feedback_gamma.xy;
    float2 uv = (float2(gid) + 0.5f) * inv_res;

    float2 jitter_uv = float2(
         frame.jitter_prev_curr.z * 0.5f,
        -frame.jitter_prev_curr.w * 0.5f
    );

    int2 max_coord = int2(int(w) - 1, int(h) - 1);
    float4 center_raw = curr_hdr.read(uint2(gid));

    float best_depth = -1.0f;
    float min_depth_3x3 = 2.0f;
    uint2 best_vel_coord = gid;

    float3 m1 = float3(0.0f);
    float3 m2 = float3(0.0f);
    float3 ycocg_min = float3( 1e9f);
    float3 ycocg_max = float3(-1e9f);

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            uint2 sc = uint2(clamp(int2(gid) + int2(dx, dy), int2(0), max_coord));
            float d = curr_depth.read(sc);
            if (d > best_depth) {
                best_depth = d;
                best_vel_coord = sc;
            }
            min_depth_3x3 = min(min_depth_3x3, d);

            float3 raw_rgb = max(curr_hdr.read(sc).rgb, float3(0.0f));
            float3 s_yc = rgb_to_ycocg(tonemap_karis(raw_rgb));
            m1 += s_yc;
            m2 += s_yc * s_yc;
            ycocg_min = min(ycocg_min, s_yc);
            ycocg_max = max(ycocg_max, s_yc);
        }
    }

    float3 unjit_hdr = sample_catmull_rom_5tap_2d(curr_hdr, linear_clamp, clamp(uv + jitter_uv, float2(0.0005f), float2(0.9995f)), tex_size);
    float3 curr_yc = clamp(rgb_to_ycocg(tonemap_karis(max(unjit_hdr, float3(0.0f)))), ycocg_min, ycocg_max);
    float3 curr_unjit_rgb = max(untonemap_karis(max(ycocg_to_rgb(curr_yc), float3(0.0f))), float3(0.0f));
    float4 curr_unjit_rgba = float4(curr_unjit_rgb, center_raw.a);

    if (taa.disocc_params.w > 0.5f) {
        dst_history.write(curr_unjit_rgba, gid);
        return;
    }

    float2 vel = velocity_tex.read(best_vel_coord).rg;
    float2 prev_uv = uv - vel;

    if (prev_uv.x <= 0.001f || prev_uv.x >= 0.999f || prev_uv.y <= 0.001f || prev_uv.y >= 0.999f) {
        dst_history.write(curr_unjit_rgba, gid);
        return;
    }

    float speed_px = length(vel * tex_size);
    bool is_static_accum = (taa.inv_res_feedback_gamma.w > 1.8f) && (speed_px < 0.02f);

    float d_curr = curr_depth.read(gid);
    float d_prev = prev_depth.sample(linear_clamp, prev_uv);
    bool disoccluded = false;

    if (!is_static_accum) {
        if ((best_depth > 1e-6f) && (d_prev <= 1e-6f) && (min_depth_3x3 > 1e-6f)) {
            disoccluded = true;
        } else if ((best_depth <= 1e-6f) && (d_prev > 1e-6f)) {
            disoccluded = true;
        } else if (d_curr > 1e-6f && d_prev > 1e-6f) {
            float z_curr = ndc_depth_to_linear_z(uv, d_curr, frame);
            float z_prev = ndc_depth_to_linear_z(prev_uv, d_prev, frame);
            float z_near_3x3 = ndc_depth_to_linear_z(uv, best_depth, frame);
            float z_far_3x3 = (min_depth_3x3 > 1e-6f) ? ndc_depth_to_linear_z(uv, min_depth_3x3, frame) : z_curr;
            float z_lo = min(z_near_3x3, z_far_3x3);
            float z_hi = max(z_near_3x3, z_far_3x3);
            float interval_err = max(max(z_lo - z_prev, z_prev - z_hi), 0.0f);
            float depth_thresh = max(taa.disocc_params.x, taa.disocc_params.y * z_curr);
            if (interval_err > depth_thresh) {
                disoccluded = true;
            }
            float3 n_curr = safe_norm3(curr_normal_rough.read(gid).xyz * 2.0f - 1.0f, float3(0.0f, 1.0f, 0.0f));
            float3 n_prev = safe_norm3(prev_normal_rough.sample(linear_clamp, prev_uv).xyz * 2.0f - 1.0f, n_curr);
            if (dot(n_curr, n_prev) < taa.disocc_params.z && speed_px > 0.25f) {
                disoccluded = true;
            }
        }
    }

    if (disoccluded) {
        dst_history.write(curr_unjit_rgba, gid);
        return;
    }

    float3 hist_rgb = is_static_accum
        ? max(prev_history.read(gid).rgb, float3(0.0f))
        : sample_catmull_rom_5tap_2d(prev_history, linear_clamp, prev_uv, tex_size);
    float3 hist_yc = rgb_to_ycocg(tonemap_karis(hist_rgb));

    float3 mu = m1 * (1.0f / 9.0f);
    float3 sigma = sqrt(max(m2 * (1.0f / 9.0f) - mu * mu, float3(0.0f)));
    float gamma = is_static_accum
        ? 2.85f
        : mix(1.25f, 0.95f, clamp(speed_px * 0.25f, 0.0f, 1.0f));

    float3 box_min = is_static_accum ? (mu - gamma * (sigma + float3(0.015f, 0.008f, 0.008f))) : max(ycocg_min, mu - gamma * sigma);
    float3 box_max = is_static_accum ? (mu + gamma * (sigma + float3(0.015f, 0.008f, 0.008f))) : min(ycocg_max, mu + gamma * sigma);
    float3 clamped_hist_yc = clamp(hist_yc, box_min, box_max);

    float feedback = clamp(taa.inv_res_feedback_gamma.z, 0.10f, 1.0f);
    float base_history_w = clamp(1.0f - feedback, 0.0f, 0.88f);
    float motion_drop = smoothstep(0.35f, 4.5f, speed_px);
    float history_w = is_static_accum ? base_history_w : mix(min(base_history_w, 0.84f), 0.16f, motion_drop);

    float3 resolved_yc = mix(curr_yc, clamped_hist_yc, history_w);
    float3 resolved_rgb = max(untonemap_karis(max(ycocg_to_rgb(resolved_yc), float3(0.0f))), float3(0.0f));
    dst_history.write(float4(resolved_rgb, center_raw.a), gid);
}

// ============================================================================
// 6. Energy-Normalized Bloom Pyramid (13-Tap Karis Downsample + 9-Tap Tent Upsample)
// ============================================================================

kernel void cs_bloom_downsample(
    constant BloomParams&            params       [[buffer(0)]],
    texture2d<float, access::sample> src_tex      [[texture(0)]],
    texture2d<float, access::write>  dst_tex      [[texture(1)]],
    sampler                          linear_clamp [[sampler(0)]],
    uint2                            gid          [[thread_position_in_grid]]
) {
    uint w = dst_tex.get_width();
    uint h = dst_tex.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    float2 dst_uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float2 ts = params.texel_threshold_knee.xy;

    float3 a   = src_tex.sample(linear_clamp, dst_uv + float2(-2.0f, -2.0f) * ts).rgb;
    float3 b   = src_tex.sample(linear_clamp, dst_uv + float2( 0.0f, -2.0f) * ts).rgb;
    float3 c   = src_tex.sample(linear_clamp, dst_uv + float2( 2.0f, -2.0f) * ts).rgb;
    float3 d   = src_tex.sample(linear_clamp, dst_uv + float2(-2.0f,  0.0f) * ts).rgb;
    float3 e   = src_tex.sample(linear_clamp, dst_uv).rgb;
    float3 f   = src_tex.sample(linear_clamp, dst_uv + float2( 2.0f,  0.0f) * ts).rgb;
    float3 g   = src_tex.sample(linear_clamp, dst_uv + float2(-2.0f,  2.0f) * ts).rgb;
    float3 h_s = src_tex.sample(linear_clamp, dst_uv + float2( 0.0f,  2.0f) * ts).rgb;
    float3 i   = src_tex.sample(linear_clamp, dst_uv + float2( 2.0f,  2.0f) * ts).rgb;

    float3 j = src_tex.sample(linear_clamp, dst_uv + float2(-1.0f, -1.0f) * ts).rgb;
    float3 k = src_tex.sample(linear_clamp, dst_uv + float2( 1.0f, -1.0f) * ts).rgb;
    float3 l = src_tex.sample(linear_clamp, dst_uv + float2(-1.0f,  1.0f) * ts).rgb;
    float3 m = src_tex.sample(linear_clamp, dst_uv + float2( 1.0f,  1.0f) * ts).rgb;

    float3 out_rgb;
    if (params.radius_clamp_mip.w > 0.5f) {
        float thresh = max(params.texel_threshold_knee.z, 0.0f);
        float knee = max(params.texel_threshold_knee.w, 1e-4f);
        float hclamp = max(params.radius_clamp_mip.y, 4.0f);

        a = bloom_prefilter(a, thresh, knee, hclamp);
        b = bloom_prefilter(b, thresh, knee, hclamp);
        c = bloom_prefilter(c, thresh, knee, hclamp);
        d = bloom_prefilter(d, thresh, knee, hclamp);
        e = bloom_prefilter(e, thresh, knee, hclamp);
        f = bloom_prefilter(f, thresh, knee, hclamp);
        g = bloom_prefilter(g, thresh, knee, hclamp);
        h_s = bloom_prefilter(h_s, thresh, knee, hclamp);
        i = bloom_prefilter(i, thresh, knee, hclamp);
        j = bloom_prefilter(j, thresh, knee, hclamp);
        k = bloom_prefilter(k, thresh, knee, hclamp);
        l = bloom_prefilter(l, thresh, knee, hclamp);
        m = bloom_prefilter(m, thresh, knee, hclamp);

        float3 g0 = (a + b + d + e) * 0.25f;
        float3 g1 = (b + c + e + f) * 0.25f;
        float3 g2 = (d + e + g + h_s) * 0.25f;
        float3 g3 = (e + f + h_s + i) * 0.25f;
        float3 g4 = (j + k + l + m) * 0.25f;

        float kw0 = karis_weight(g0) * 0.125f;
        float kw1 = karis_weight(g1) * 0.125f;
        float kw2 = karis_weight(g2) * 0.125f;
        float kw3 = karis_weight(g3) * 0.125f;
        float kw4 = karis_weight(g4) * 0.500f;
        out_rgb = (g0 * kw0 + g1 * kw1 + g2 * kw2 + g3 * kw3 + g4 * kw4) / max(kw0 + kw1 + kw2 + kw3 + kw4, 1e-5f);
    } else {
        out_rgb = e * 0.125f
            + (a + c + g + i) * 0.03125f
            + (b + d + f + h_s) * 0.0625f
            + (j + k + l + m) * 0.125f;
    }

    dst_tex.write(float4(max(out_rgb, float3(0.0f)), 1.0f), gid);
}

kernel void cs_bloom_upsample(
    constant BloomParams&            params       [[buffer(0)]],
    texture2d<float, access::sample> smaller_mip  [[texture(0)]],
    texture2d<float, access::sample> current_mip  [[texture(1)]],
    texture2d<float, access::write>  dst_mip      [[texture(2)]],
    sampler                          linear_clamp [[sampler(0)]],
    uint2                            gid          [[thread_position_in_grid]]
) {
    uint w = dst_mip.get_width();
    uint h = dst_mip.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float filter_r = (params.radius_clamp_mip.x > 0.05f) ? params.radius_clamp_mip.x : 1.0f;
    float2 ts = params.texel_threshold_knee.xy * filter_r;

    float3 tent =
        smaller_mip.sample(linear_clamp, uv + float2(-1.0f, -1.0f) * ts).rgb * (1.0f / 16.0f) +
        smaller_mip.sample(linear_clamp, uv + float2( 0.0f, -1.0f) * ts).rgb * (2.0f / 16.0f) +
        smaller_mip.sample(linear_clamp, uv + float2( 1.0f, -1.0f) * ts).rgb * (1.0f / 16.0f) +
        smaller_mip.sample(linear_clamp, uv + float2(-1.0f,  0.0f) * ts).rgb * (2.0f / 16.0f) +
        smaller_mip.sample(linear_clamp, uv).rgb                             * (4.0f / 16.0f) +
        smaller_mip.sample(linear_clamp, uv + float2( 1.0f,  0.0f) * ts).rgb * (2.0f / 16.0f) +
        smaller_mip.sample(linear_clamp, uv + float2(-1.0f,  1.0f) * ts).rgb * (1.0f / 16.0f) +
        smaller_mip.sample(linear_clamp, uv + float2( 0.0f,  1.0f) * ts).rgb * (2.0f / 16.0f) +
        smaller_mip.sample(linear_clamp, uv + float2( 1.0f,  1.0f) * ts).rgb * (1.0f / 16.0f);

    float3 base = current_mip.sample(linear_clamp, uv).rgb;
    dst_mip.write(float4(base + tent, 1.0f), gid);
}

// ============================================================================
// 7. Thin-Lens Depth of Field (Half-Res Signed CoC + Separated Near/Far Gather)
// ============================================================================

kernel void cs_dof_coc(
    constant FrameUniforms&          frame        [[buffer(0)]],
    constant DofParams&              dof          [[buffer(1)]],
    texture2d<float, access::sample> src_hdr      [[texture(0)]],
    depth2d<float, access::sample>   depth_tex    [[texture(1)]],
    texture2d<float, access::write>  dst_coc_hdr  [[texture(2)]],
    sampler                          linear_clamp [[sampler(0)]],
    uint2                            gid          [[thread_position_in_grid]]
) {
    uint w = dst_coc_hdr.get_width();
    uint h = dst_coc_hdr.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float3 hdr = src_hdr.sample(linear_clamp, uv).rgb;
    float d = depth_tex.sample(linear_clamp, uv);
    float lin_z = ndc_depth_to_linear_z(uv, d, frame);

    float focus_dist = max(dof.lens_params.x, 0.06f);
    float coc_scale = clamp(dof.lens_params.y, 0.0f, 5.0f);
    float max_r = clamp(dof.lens_params.z, 1.0f, 12.0f);

    float signed_coc = ((lin_z - focus_dist) / max(lin_z, 0.05f)) * coc_scale * max_r;
    signed_coc = clamp(signed_coc, -max_r, max_r);

    dst_coc_hdr.write(float4(hdr, signed_coc), gid);
}

kernel void cs_dof_gather(
    constant DofParams&              dof          [[buffer(0)]],
    texture2d<float, access::sample> src_coc_hdr  [[texture(0)]],
    texture2d<float, access::write>  dst_dof_hdr  [[texture(1)]],
    sampler                          linear_clamp [[sampler(0)]],
    uint2                            gid          [[thread_position_in_grid]]
) {
    uint w = dst_dof_hdr.get_width();
    uint h = dst_dof_hdr.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    float2 inv_res = float2(1.0f / float(max(w, 1u)), 1.0f / float(max(h, 1u)));
    float2 uv = (float2(gid) + 0.5f) * inv_res;

    float4 center = src_coc_hdr.sample(linear_clamp, uv);
    float center_coc = center.a;
    float max_r = clamp(dof.lens_params.z, 1.0f, 12.0f);

    float phi = interleaved_gradient_noise(float2(gid), 0.0f) * kTwoPi;

    float3 far_sum = float3(0.0f);
    float  far_w = 0.0f;
    float3 near_sum = float3(0.0f);
    float  near_w = 0.0f;

    if (center_coc > 0.25f) {
        far_sum += center.rgb;
        far_w += 1.0f;
    }

    constexpr uint kTaps = 16u;
    for (uint i = 0u; i < kTaps; ++i) {
        float2 disk = vogel_disk_sample(i, kTaps, phi);
        float tap_r = length(disk) * max_r;
        float2 suv = clamp(uv + disk * max_r * inv_res, float2(0.001f), float2(0.999f));
        float4 s = src_coc_hdr.sample(linear_clamp, suv);
        float scoc = s.a;

        if (scoc < -0.25f) {
            float near_r = -scoc;
            float w_n = smoothstep(tap_r - 1.0f, tap_r + 1.0f, near_r);
            near_sum += s.rgb * w_n;
            near_w += w_n;
        }

        if (scoc > 0.25f && center_coc > -0.25f) {
            float eff_r = min(scoc, max(center_coc, 0.25f));
            float w_f = smoothstep(tap_r - 1.0f, tap_r + 1.0f, eff_r);
            far_sum += s.rgb * w_f;
            far_w += w_f;
        }
    }

    float3 far_col = (far_w > 1e-4f) ? (far_sum / far_w) : center.rgb;
    float3 near_col = (near_w > 1e-4f) ? (near_sum / near_w) : center.rgb;

    float near_alpha = clamp(near_w / (float(kTaps) * 0.45f), 0.0f, 1.0f);
    float far_alpha = smoothstep(0.35f, 2.2f, center_coc);
    float3 out_col = mix(far_col, near_col, near_alpha);
    float out_blend = clamp(max(near_alpha, far_alpha), 0.0f, 1.0f);

    dst_dof_hdr.write(float4(out_col, out_blend), gid);
}

// ============================================================================
// 8. Final Post-Processing & 6 Analytical Tone Mappers -> BGRA8Unorm_sRGB
// ============================================================================

struct FullscreenVSOut {
    float4 position [[position]];
    float2 uv;
};

vertex FullscreenVSOut vs_fullscreen(uint vid [[vertex_id]]) {
    float2 pos = float2(float((vid & 1u) << 2u) - 1.0f, float((vid & 2u) << 1u) - 1.0f);
    FullscreenVSOut out;
    out.position = float4(pos, 0.0f, 1.0f);
    out.uv = ndc_to_uv(pos);
    return out;
}

fragment float4 fs_post_tonemap(
    FullscreenVSOut                  in           [[stage_in]],
    constant FrameUniforms&          frame        [[buffer(0)]],
    texture2d<float, access::sample> scene_hdr    [[texture(0)]],
    texture2d<float, access::sample> bloom_tex    [[texture(1)]],
    texture2d<float, access::sample> dof_tex      [[texture(2)]],
    texture2d<float, access::sample> velocity_tex [[texture(3)]],
    sampler                          linear_clamp [[sampler(0)]]
) {
    float2 hdr_inv = float2(
        1.0f / float(max(scene_hdr.get_width(), 1u)),
        1.0f / float(max(scene_hdr.get_height(), 1u))
    );
    return evaluate_post_tonemap_shared(
        frame, scene_hdr, bloom_tex, dof_tex, velocity_tex, linear_clamp,
        in.uv, in.position.xy, hdr_inv
    );
}
