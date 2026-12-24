// Shared GLSL fiber evaluation helper included by `forward_fiber_core.frag` and `forward_fiber_fringe.frag`.

#ifndef PRIMAT_RENDER3D_GLSL_FORWARD_FIBER_COMMON_H
#define PRIMAT_RENDER3D_GLSL_FORWARD_FIBER_COMMON_H

layout(std430, set = 1, binding = 4) readonly buffer MaterialsBlock {
    GpuFiberMaterial u_materials[];
};

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec3 v_world_tangent;
layout(location = 3) in vec3 v_world_bitangent;
layout(location = 4) in vec4 v_color0;
layout(location = 5) in vec2 v_uv0;
layout(location = 6) in vec2 v_uv1;
layout(location = 7) in vec4 v_aux0;
layout(location = 8) in vec4 v_aux1;

layout(location = 0) out vec4 out_color;

vec3 hsv_to_rgb_linear(float h_deg_01, float s, float v) {
    vec3 k = vec3(1.0, 2.0 / 3.0, 1.0 / 3.0);
    vec3 p = abs(fract(vec3(h_deg_01) + k) * 6.0 - 3.0);
    vec3 srgb = v * mix(vec3(1.0), clamp(p - 1.0, vec3(0.0), vec3(1.0)), s);
    return srgb_to_linear(srgb);
}

vec3 coverage_heatmap_linear(float cov) {
    float t = clamp(cov, 0.0, 1.0);
    vec3 c0 = vec3(0.08, 0.06, 0.34);
    vec3 c1 = vec3(0.05, 0.58, 0.88);
    vec3 c2 = vec3(0.14, 0.82, 0.44);
    vec3 c3 = vec3(0.98, 0.78, 0.14);
    vec3 c4 = vec3(1.00, 0.99, 0.96);
    vec3 srgb;
    if (t < 0.25) {
        srgb = mix(c0, c1, t * 4.0);
    } else if (t < 0.50) {
        srgb = mix(c1, c2, (t - 0.25) * 4.0);
    } else if (t < 0.75) {
        srgb = mix(c2, c3, (t - 0.50) * 4.0);
    } else {
        srgb = mix(c3, c4, (t - 0.75) * 4.0);
    }
    return srgb_to_linear(srgb);
}

struct FiberEvalOutput {
    vec3  color;
    float coverage;
    bool  force_opaque_quad;
};

FiberEvalOutput evaluate_fiber_fragment_vk(vec2 dTdx_dy_var, bool is_fringe_pass) {
    GpuFiberMaterial mat = u_materials[u_part.material_index_flags.x];

    vec3 T = safe_norm3(v_aux0.xyz, vec3(0.0, -1.0, 0.0));
    float subpx_cov = clamp(v_aux0.w, 0.0, 1.0);
    float opt_diam_px = max(v_aux1.x, 0.0);
    float raster_diam_px = max(v_aux1.y, 0.0);
    int profile_id = int(floor(max(v_uv1.y, 0.0) + 1e-4));
    float strand_seed = fract(max(v_uv1.y, 0.0));

    vec3 T_cortex = clamp(v_color0.rgb, vec3(0.002), vec3(0.965));
    float strand_var = clamp(v_color0.a, 0.0, 1.0);
    float u_across = clamp(v_uv0.x, 0.0, 1.0);
    float v_along = clamp(v_uv0.y, 0.0, 1.0);
    float canopy_exp = clamp(v_uv1.x, 0.08, 1.0);
    float stylize = clamp(mat.hair_params.w, 0.0, 1.0);

    vec3 V = camera_view_dir_world(u_frame, v_world_pos);
    vec3 N_macro = safe_norm3(v_world_normal, vec3(0.0, 1.0, 0.0));
    if (profile_id < 10 && !gl_FrontFacing) {
        N_macro = -N_macro;
    }

    float h = u_across * 2.0 - 1.0;
    vec3 S_lat = safe_norm3(v_world_bitangent, safe_norm3(cross(T, V), vec3(1.0, 0.0, 0.0)));
    vec3 N_cam = safe_norm3(V - T * dot(V, T), N_macro);
    float cyl_z = sqrt(max(1.0 - h * h, 0.04));
    vec3 N_cyl = safe_norm3(N_cam * cyl_z + S_lat * h, N_cam);

    float coverage = 1.0;
    if (profile_id >= 10) {
        coverage = eval_cylindrical_fiber_coverage(
            u_across, v_along, subpx_cov, opt_diam_px, profile_id, stylize, raster_diam_px
        );
        if (profile_id == 13) {
            float grazing = pow(clamp(1.0 - abs(dot(N_macro, V)), 0.0, 1.0), 2.15);
            coverage *= clamp(0.10 + 0.88 * grazing, 0.0, 0.90);
        }
    } else {
        float edge_envelope = sin(u_across * kPi);
        float tip_fade = 1.0 - smoothstep(0.66, 1.0, v_along) * mix(0.82, 0.35, stylize);
        coverage = clamp(edge_envelope * tip_fade * 1.38, 0.0, 1.0);
    }

    uint debug_mode = u_frame.light_count_shadow_count_debug_mode_flags.z;
    FiberEvalOutput res;

    if (debug_mode == kDebugViewFiberGeometry) {
        if (is_fringe_pass || subpx_cov <= 0.001) {
            res.color = vec3(0.0); res.coverage = 0.0; res.force_opaque_quad = true;
            return res;
        }
        float border = smoothstep(0.76, 0.94, abs(h));
        float center_axis = 1.0 - smoothstep(0.0, 0.14, abs(h));
        vec3 geo_srgb = mix(vec3(0.16, 0.62, 0.92), vec3(0.98, 0.96, 0.32), center_axis * 0.65);
        geo_srgb = mix(geo_srgb, vec3(0.98, 0.36, 0.24), border * 0.85);
        res.color = srgb_to_linear(geo_srgb); res.coverage = 1.0; res.force_opaque_quad = true;
        return res;
    }
    if (debug_mode == kDebugViewFiberCoverage) {
        if (is_fringe_pass || coverage <= 0.002) {
            res.color = vec3(0.0); res.coverage = 0.0; res.force_opaque_quad = true;
            return res;
        }
        res.color = coverage_heatmap_linear(coverage); res.coverage = 1.0; res.force_opaque_quad = true;
        return res;
    }
    if (debug_mode == kDebugViewFiberStrandId) {
        if (is_fringe_pass || coverage <= 0.015) {
            res.color = vec3(0.0); res.coverage = 0.0; res.force_opaque_quad = true;
            return res;
        }
        float hue = fract(strand_seed * 7.61803399 + strand_var * 3.14159 + float(profile_id) * 0.23);
        float seg_idx = floor(v_along * 14.0);
        float seg_band = (r3d_fmod(seg_idx, 2.0) < 0.5) ? 0.96 : 0.56;
        res.color = hsv_to_rgb_linear(hue, 0.82, seg_band); res.coverage = 1.0; res.force_opaque_quad = true;
        return res;
    }

    if (is_fringe_pass) {
        if (coverage >= 0.96 || coverage <= 0.002) {
            res.color = vec3(0.0); res.coverage = 0.0; res.force_opaque_quad = false;
            return res;
        }
    } else {
        if (coverage < 0.96) {
            res.color = vec3(0.0); res.coverage = 0.0; res.force_opaque_quad = false;
            return res;
        }
    }

    vec3 A_ms_env = min((T_cortex * 0.32) / max(vec3(1.0) - T_cortex * 0.65, vec3(0.10)), vec3(0.92));
    if (debug_mode == kDebugViewFiberFlatUnlit) {
        res.color = A_ms_env; res.coverage = coverage; res.force_opaque_quad = false;
        return res;
    }
    if (debug_mode == kDebugViewLinearDepth) {
        res.color = eval_linear_depth_vis(u_frame, v_world_pos); res.coverage = coverage; res.force_opaque_quad = false;
        return res;
    }

    float base_r = (mat.coverage_params.z > 0.05) ? mat.coverage_params.z : 0.27;
    if (profile_id == 11) {
        base_r = clamp(base_r + 0.07, 0.16, 0.46);
    } else if (profile_id == 12) {
        base_r = clamp(base_r + 0.05, 0.16, 0.44);
    } else if (profile_id == 13) {
        base_r = 0.34;
    }
    float raw_long_r = clamp(mix(base_r, 0.44, stylize) + (strand_var - 0.5) * 0.04, 0.10, 0.48);
    float tang_aa_var = clamp(dTdx_dy_var.x + dTdx_dy_var.y, 0.0, 0.14);
    float long_rough = clamp(sqrt(raw_long_r * raw_long_r + tang_aa_var), 0.11, 0.55);
    float strand_glint = (strand_seed - 0.5) * (1.0 - stylize * 0.5);

    float sheen_scale = clamp(mat.hair_params.x, 0.0, 2.0)
        * ((profile_id == 12) ? 0.26 : ((profile_id == 11) ? 0.52 : 0.90));
    float trt_scale   = clamp(mat.hair_params.y, 0.1, 2.0) * ((profile_id == 12) ? 0.65 : 1.05);
    float tt_scale    = clamp(mat.hair_light_hint.w, 0.0, 1.25) * ((profile_id == 13) ? 1.20 : 1.0);

    float root_depth = (1.0 - smoothstep(0.0, 0.18, v_along)) * ((profile_id == 10) ? 1.15 : 0.55);
    ScreenAuxSample saux = sample_screen_aux(u_frame, u_screen_ao_tex, u_linear_clamp, gl_FragCoord.xy, N_macro);
    float env_occ_layers = (1.0 - canopy_exp) * 2.0 + root_depth + (1.0 - saux.screen_ao) * 1.1;
    vec3 trans_env_base = clamp(T_cortex * 0.88 + vec3(0.08), vec3(0.09), vec3(0.94));
    vec3 env_trans_filter = pow(trans_env_base, vec3(env_occ_layers * 0.68));
    float spec_env_occ = clamp(canopy_exp * (0.45 + 0.55 * saux.screen_ao) * (1.0 - root_depth * 0.42), 0.06, 1.0);

    float ibl_scale = u_frame.env_params.x * u_frame.env_params.z;
    vec3 sh_irrad = eval_sh_diffuse_irradiance(u_frame, safe_norm3(mix(N_cyl, N_macro, 0.62), N_macro), u_frame.env_params.y) * ibl_scale;
    vec3 ibl_diffuse = sh_irrad * A_ms_env * env_trans_filter;

    vec3 N_aniso = safe_norm3(N_cam - T * (-0.045 + strand_glint * 0.02), N_cyl);
    vec3 R_aniso = reflect(-V, N_aniso);
    vec3 R_env = rotate_y(R_aniso, -u_frame.env_params.y);
    float max_mip = float(max(u_frame.post_flags_and_counts.y, 1u) - 1u);
    float ibl_mip = clamp(sqrt(long_rough * 1.35) * max_mip, 1.5, max_mip);
    vec3 env_spec_rad = R3D_SAMPLE_CUBE_LOD(u_ibl_cube, u_linear_clamp, R_env, ibl_mip).rgb * ibl_scale;
    float env_luma = luminance_rec709(env_spec_rad);
    env_spec_rad = mix(vec3(env_luma), env_spec_rad, 0.32);
    float cos_v_cyl = clamp(dot(N_aniso, V), 0.08, 1.0);
    float F_env = 0.0465 + (0.24 - 0.0465) * pow(1.0 - cos_v_cyl, 4.0);
    vec3 ibl_specular = env_spec_rad * (F_env * spec_env_occ * sheen_scale * 0.10 * cyl_z);
    vec3 indirect_total = ibl_diffuse + ibl_specular;

    float pre_exposure = u_frame.env_params.z;
    bool recv_shadows = (u_part.material_index_flags.w != 0u);
    int key_shadow_idx = (u_frame.key_light_dir_shadow.w >= -0.25) ? int(u_frame.key_light_dir_shadow.w + 0.5) : -1;

    vec3 direct_diffuse = vec3(0.0);
    vec3 direct_specular = vec3(0.0);
    vec3 direct_transmission = vec3(0.0);
    float key_shadow_vis = 1.0;
    uint light_count = get_active_light_count_vk();

    for (uint i = 0u; i < light_count; ++i) {
        uint lidx = get_active_light_index_vk(i);
        GpuLight light = u_lights[lidx];
        LightSample ls = evaluate_light(light, v_world_pos, pre_exposure);
        if (max(ls.illuminance.r, max(ls.illuminance.g, ls.illuminance.b)) <= 1e-6) {
            continue;
        }
        float vis = 1.0;
        if (recv_shadows && ls.shadow_idx >= 0) {
            vis = eval_fiber_shadow_vis_vk(ls.shadow_idx, v_world_pos, N_macro, ls.L, gl_FragCoord.xy);
            if (ls.shadow_idx == key_shadow_idx) {
                vis = min(vis, mix(1.0, saux.contact_shadow, 0.55));
                key_shadow_vis = vis;
            }
        }
        float min_trans_floor = dot(T_cortex, vec3(0.3333)) * 0.24;
        float eff_vis = mix(min_trans_floor, 1.0, vis);

        HairBcsdfLobes lobes = eval_marschner_chiang_hair_lobes(
            T, N_macro, V, ls.L, T_cortex, long_rough, h,
            canopy_exp * (1.0 - root_depth * 0.38),
            strand_glint, sheen_scale, trt_scale, tt_scale,
            ls.illuminance * eff_vis
        );
        direct_diffuse      += lobes.diffuse;
        direct_specular     += lobes.specular;
        direct_transmission += lobes.transmission;
    }

    vec3 direct_total = direct_diffuse + direct_specular + direct_transmission;
    vec3 final_rgb = direct_total + indirect_total;

    if (debug_mode != kDebugViewFinal) {
        if (debug_mode == kDebugViewFiberDiffuse) {
            final_rgb = direct_diffuse + ibl_diffuse;
        } else if (debug_mode == kDebugViewFiberSpecular) {
            final_rgb = direct_specular + ibl_specular;
        } else if (debug_mode == kDebugViewFiberTransmission) {
            final_rgb = direct_transmission;
        } else {
            final_rgb = apply_debug_view_mode(
                debug_mode, final_rgb, A_ms_env, N_cyl, long_rough, 0.0,
                spec_env_occ, direct_total, indirect_total, key_shadow_vis, direct_transmission
            );
        }
    }

    res.color = final_rgb;
    res.coverage = coverage;
    res.force_opaque_quad = false;
    return res;
}

#endif // PRIMAT_RENDER3D_GLSL_FORWARD_FIBER_COMMON_H
