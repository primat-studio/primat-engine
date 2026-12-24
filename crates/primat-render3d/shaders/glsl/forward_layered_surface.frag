#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(std430, set = 1, binding = 4) readonly buffer MaterialsBlock {
    GpuLayeredSurfaceMaterial u_materials[];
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

void main() {
    GpuLayeredSurfaceMaterial mat = u_materials[u_part.material_index_flags.x];

    bool has_aux = (u_part.material_index_flags.z != 0u);
    vec4 meta = v_aux0;
    vec3 world_pos = v_world_pos;
    vec3 p_ref = (has_aux && meta.w > 0.5) ? meta.xyz : world_pos;
    float strain = (has_aux && meta.w > 1.05) ? clamp(meta.w - 1.5, -0.65, 0.65) : 0.0;

    vec4 masks = has_aux ? clamp(v_color0, vec4(0.0), vec4(1.0)) : vec4(1.0, 0.0, 1.0, 1.0);
    float sss_mask = masks.r;
    float secondary_mask = masks.g;
    float translucency_mask = masks.b;
    float relief_mask = masks.a;

    vec3 albedo = mix(mat.base_color_rough.rgb, mat.secondary_color_rough.rgb, secondary_mask);
    float base_rough = mix(mat.base_color_rough.w, mat.secondary_color_rough.w, secondary_mask);

    mat3 tbn = reconstruct_tbn_vectors(v_world_normal, v_world_tangent, v_world_bitangent, gl_FrontFacing);
    vec3 smooth_n = tbn[2];
    vec3 world_micro_n = smooth_n;

    if (kSpecHasMicroRelief) {
        float relief_strength = clamp(mat.micro_relief_fuzz_pad.x, 0.0, 2.0) * relief_mask;
        if (relief_strength > 1e-3) {
            float freq = clamp(mat.micro_relief_fuzz_pad.y, 10.0, 4000.0);
            float cells = voronoi_cells_3d(p_ref, freq);
            float strain_furrow = (strain < -0.02)
                ? (noise3d(p_ref * (freq * 0.35)) * clamp(-strain * 1.8, 0.0, 0.6))
                : 0.0;
            float height = (cells * 0.7 - strain_furrow) * (1.0 - clamp(strain * 0.8, 0.0, 0.5));
            world_micro_n = perturb_normal_surface_gradient(world_pos, tbn, height, 0.00045 * relief_strength);
        }
    }

    float aa_rough = apply_specular_aa(clamp(base_rough, 0.05, 0.96), smooth_n);
    float coat_w = kSpecHasClearcoat ? clamp(mat.translucency_thickness_coat.z, 0.0, 1.0) : 0.0;
    float coat_rough = clamp(apply_specular_aa(max(mat.translucency_thickness_coat.w, 0.05), smooth_n), 0.05, 0.65);
    vec3 f0 = vec3(compute_dielectric_f0(mix(0.38, 0.50, coat_w)));

    vec3 V = camera_view_dir_world(u_frame, world_pos);
    ScreenAuxSample saux = sample_screen_aux(u_frame, u_screen_ao_tex, u_linear_clamp, gl_FragCoord.xy, smooth_n);

    vec2 dfg;
    vec3 energy_comp;
    IblResult ibl = evaluate_ibl(
        u_frame, u_ibl_cube, u_dfg_lut, u_linear_clamp,
        world_micro_n, V, saux.diffuse_normal, albedo, f0, 0.0, aa_rough,
        saux.screen_ao, coat_w * 0.6, coat_rough, dfg, energy_comp
    );

    float dn_len = length(r3d_fwidth(smooth_n));
    float dp_len = max(length(r3d_fwidth(world_pos)), 1e-4);
    float curvature = clamp((dn_len / dp_len) * 0.0095, 0.0, 1.0);

    float sss_eff = kSpecHasSubsurface ? clamp(mat.sss_color_strength.w * (0.35 + 0.65 * sss_mask), 0.0, 1.35) : 0.0;
    float lut_blend = clamp(sss_eff, 0.0, 1.0);
    float translucency = kSpecHasSubsurface ? clamp(mat.translucency_thickness_coat.x * translucency_mask, 0.0, 1.0) : 0.0;
    float thickness_scale = clamp(mat.translucency_thickness_coat.y, 0.25, 3.0);
    vec3 sigma_a = (vec3(1.05) - clamp(mat.sss_color_strength.rgb, vec3(0.05), vec3(0.98))) * 48.0;
    float thickness_m = mix(0.028, 0.0045, translucency) * thickness_scale;
    vec3 beer_lambert = exp(-sigma_a * thickness_m);

    float ndotv = clamp(dot(world_micro_n, V), 0.0, 1.0);
    float fuzz_grazing = kSpecHasSubsurface
        ? (pow(max(1.0 - ndotv, 0.0), 4.0) * clamp(mat.micro_relief_fuzz_pad.z, 0.0, 1.5) * 0.08 * (1.0 - secondary_mask))
        : 0.0;
    vec3 fuzz_tint = mix(vec3(0.92, 0.88, 0.84), albedo + vec3(0.10), 0.5);

    float pre_exposure = u_frame.env_params.z;
    bool recv_shadows = (u_part.material_index_flags.w != 0u);
    int key_shadow_idx = (u_frame.key_light_dir_shadow.w >= -0.25) ? int(u_frame.key_light_dir_shadow.w + 0.5) : -1;

    vec3 direct_diffuse = vec3(0.0);
    vec3 direct_specular = vec3(0.0);
    vec3 direct_sss = vec3(0.0);
    float key_shadow_vis = 1.0;

    uint light_count = get_active_light_count_vk();
    for (uint i = 0u; i < light_count; ++i) {
        uint lidx = get_active_light_index_vk(i);
        GpuLight light = u_lights[lidx];
        LightSample ls = evaluate_light(light, world_pos, pre_exposure);
        if (max(ls.illuminance.r, max(ls.illuminance.g, ls.illuminance.b)) <= 1e-6) {
            continue;
        }
        float vis = 1.0;
        if (recv_shadows && ls.shadow_idx >= 0) {
            vis = eval_shadow_vis_vk(ls.shadow_idx, world_pos, smooth_n, ls.L, light.shadow_bias_normal_penumbra.z, gl_FragCoord.xy);
            if (ls.shadow_idx == key_shadow_idx) {
                vis = min(vis, saux.contact_shadow);
                key_shadow_vis = vis;
            }
        }

        vec3 lit_illum = ls.illuminance * vis;
        float ndotl_macro = dot(smooth_n, ls.L);
        float ndotl_micro = max(dot(world_micro_n, ls.L), 0.0);

        float NoV = max(dot(world_micro_n, V), 1e-4);
        vec3 H = safe_norm3(V + ls.L, world_micro_n);
        float LoH = clamp(dot(ls.L, H), 0.0, 1.0);
        vec3 F = F_Schlick(LoH, f0, 1.0);

        float coat_atten = 1.0;
        if (kSpecHasClearcoat && coat_w > 1e-3 && ndotl_macro > 1e-5) {
            vec3 H_s = safe_norm3(V + ls.L, smooth_n);
            float NoH_s = clamp(dot(smooth_n, H_s), 0.0, 1.0);
            float LoH_s = clamp(dot(ls.L, H_s), 0.0, 1.0);
            float cc_alpha = perceptual_to_alpha(coat_rough);
            float Dc = D_GGX(NoH_s, cc_alpha);
            float Vc = V_Kelemen(LoH_s);
            float Fc = F_Schlick_scalar(LoH_s, 0.04, 1.0) * coat_w;
            coat_atten = 1.0 - Fc;
            direct_specular += vec3(Dc * Vc * Fc) * (lit_illum * max(ndotl_macro, 0.0));
        }

        vec3 eff_ndotl = vec3(ndotl_micro);
        if (kSpecHasSubsurface && lut_blend > 1e-4) {
            vec3 lut_wrap = R3D_SAMPLE_2D(u_sss_lut, u_linear_clamp, vec2(ndotl_macro * 0.5 + 0.5, curvature)).rgb;
            vec3 tinted_wrap = mix(vec3(dot(lut_wrap, vec3(0.3333))), lut_wrap * (mat.sss_color_strength.rgb + vec3(0.35)), 0.45);
            eff_ndotl = mix(vec3(ndotl_micro), tinted_wrap, lut_blend);
        }
        direct_diffuse += (albedo * (vec3(1.0) - F) * (coat_atten * kInvPi)) * eff_ndotl * lit_illum;

        if (ndotl_micro > 1e-5) {
            float alpha = perceptual_to_alpha(aa_rough);
            float NoH = clamp(dot(world_micro_n, H), 0.0, 1.0);
            float D = D_GGX(NoH, alpha);
            float Vis = V_SmithGGXCorrelated(NoV, ndotl_micro, alpha);
            direct_specular += ((D * Vis) * F * energy_comp * coat_atten) * (lit_illum * ndotl_micro);
        }

        if (kSpecHasSubsurface) {
            float thin_gate = translucency * translucency;
            if (thin_gate > 1e-4 && ndotl_macro < 0.15) {
                float back_n = clamp(-ndotl_macro, 0.0, 1.0);
                float back_v = pow(clamp(dot(V, -ls.L), 0.0, 1.0), 3.0);
                float back_align = back_n * (0.45 + 0.55 * back_v);
                float trans_vis = (ls.shadow_idx >= 0 && recv_shadows) ? mix(0.22 * thin_gate, 1.0, vis) : 1.0;
                direct_sss += beer_lambert * albedo * mat.sss_color_strength.rgb
                    * (vec3(1.0) - F) * (coat_atten * back_align * thin_gate * sss_eff * kInvPi * 0.48)
                    * (ls.illuminance * trans_vis);
            }

            if (fuzz_grazing > 1e-5) {
                float asperity_l = smoothstep(-0.25, 0.55, ndotl_macro);
                direct_sss += fuzz_tint * (fuzz_grazing * asperity_l * coat_atten * kInvPi) * lit_illum;
            }
        }
    }

    vec3 direct_total = direct_diffuse + direct_specular + direct_sss;
    vec3 indirect_total = ibl.diffuse + ibl.specular;
    vec3 final_rgb = direct_total + indirect_total;

    uint debug_mode = u_frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth) {
        final_rgb = eval_linear_depth_vis(u_frame, world_pos);
    } else if (debug_mode != kDebugViewFinal) {
        final_rgb = apply_debug_view_mode(
            debug_mode, final_rgb, albedo, world_micro_n, aa_rough, 0.0,
            saux.screen_ao, direct_total, indirect_total, key_shadow_vis, direct_sss
        );
    }

    out_color = vec4(final_rgb, 1.0);
}
