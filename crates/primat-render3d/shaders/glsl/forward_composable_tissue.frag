#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(std430, set = 1, binding = 4) readonly buffer MaterialsBlock {
    GpuComposableTissueMaterial u_materials[];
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
    uint mat_idx = u_part.material_index_flags.x;
    bool has_aux = (u_part.material_index_flags.z != 0u);
    vec3 world_pos = v_world_pos;
    mat3 tbn = reconstruct_tbn_vectors(v_world_normal, v_world_tangent, v_world_bitangent, gl_FrontFacing);
    vec3 V = camera_view_dir_world(u_frame, world_pos);

    ComposableTissueEval ev;
    R3D_EVAL_COMPOSABLE_TISSUE_SURFACE(
        u_materials[mat_idx], world_pos, tbn, V, has_aux, v_aux0, v_color0, v_uv1, ev
    );

    ScreenAuxSample saux = sample_screen_aux(u_frame, u_screen_ao_tex, u_linear_clamp, gl_FragCoord.xy, ev.smooth_n);
    float combined_ao = min(ev.raw_ao, saux.screen_ao);

    vec2 dfg;
    vec3 energy_comp;
    IblResult ibl = evaluate_ibl(
        u_frame, u_ibl_cube, u_dfg_lut, u_linear_clamp,
        ev.world_micro_n, V, saux.diffuse_normal, ev.lit_albedo, ev.f0, 0.0, ev.aa_rough,
        combined_ao, ev.sebum_cc, ev.sebum_cc_rough, dfg, energy_comp
    );
    // Stage 8B: Rough-surface corneocyte & vellus grazing Fresnel micro-occlusion on IBL specular
    float ibl_nov = clamp(dot(ev.world_micro_n, V), 0.0, 1.0);
    ibl.specular *= mix(ev.f90, 1.0, pow(ibl_nov, 0.65));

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
            vis = eval_shadow_vis_vk(ls.shadow_idx, world_pos, ev.smooth_n, ls.L, light.shadow_bias_normal_penumbra.z, gl_FragCoord.xy);
            if (ls.shadow_idx == key_shadow_idx) {
                vis = min(vis, saux.contact_shadow);
                key_shadow_vis = vis;
            }
        }

        vec3 lit_illum = ls.illuminance * vis;
        float ndotl_macro = dot(ev.smooth_n, ls.L);
        float ndotl_micro = max(dot(ev.world_micro_n, ls.L), 0.0);

        float NoV = max(dot(ev.world_micro_n, V), 1e-4);
        vec3 H = safe_norm3(V + ls.L, ev.world_micro_n);
        float LoH = clamp(dot(ls.L, H), 0.0, 1.0);
        vec3 F = F_Schlick(LoH, ev.f0, ev.f90);

        float coat_atten = 1.0;
        if (kSpecHasClearcoat && ev.sebum_cc > 1e-3 && ndotl_macro > 1e-5) {
            float ndotl_coat = max(dot(ev.coat_n, ls.L), 0.0);
            if (ndotl_coat > 1e-5) {
                float NoV_c = max(dot(ev.coat_n, V), 1e-4);
                vec3 H_c = safe_norm3(V + ls.L, ev.coat_n);
                float NoH_c = clamp(dot(ev.coat_n, H_c), 0.0, 1.0);
                float LoH_c = clamp(dot(ls.L, H_c), 0.0, 1.0);
                float cc_alpha = perceptual_to_alpha(ev.sebum_cc_rough);
                float Dc = D_GGX(NoH_c, cc_alpha);
                float Vc = V_SmithGGXCorrelated(NoV_c, ndotl_coat, cc_alpha);
                float Fc = F_Schlick_scalar(LoH_c, ev.coat_f0, ev.coat_f90) * ev.sebum_cc;
                coat_atten = 1.0 - Fc;
                direct_specular += vec3(Dc * Vc * Fc) * (lit_illum * ndotl_coat);
            }
        }

        vec3 eff_ndotl = vec3(ndotl_micro);
        if (kSpecHasSubsurface && ev.lut_blend > 1e-4) {
            vec3 lut_wrap = R3D_SAMPLE_2D(u_sss_lut, u_linear_clamp, vec2(ndotl_macro * 0.5 + 0.5, ev.curvature)).rgb;
            eff_ndotl = mix(vec3(ndotl_micro), lut_wrap, ev.lut_blend);
        }
        direct_diffuse += (ev.lit_albedo * (vec3(1.0) - F) * (coat_atten * kInvPi)) * eff_ndotl * lit_illum;

        if (ndotl_micro > 1e-5) {
            float alpha = perceptual_to_alpha(ev.aa_rough);
            float NoH = clamp(dot(ev.world_micro_n, H), 0.0, 1.0);
            float D = D_GGX(NoH, alpha);
            float Vis = V_SmithGGXCorrelated(NoV, ndotl_micro, alpha);
            direct_specular += ((D * Vis) * F * energy_comp * coat_atten) * (lit_illum * ndotl_micro);
        }

        if (kSpecHasSubsurface) {
            if (ev.thin_gate > 1e-4 && ndotl_macro < 0.15) {
                float back_n = clamp(-ndotl_macro, 0.0, 1.0);
                float back_v = pow(clamp(dot(V, -ls.L), 0.0, 1.0), 3.0);
                float back_align = back_n * (0.45 + 0.55 * back_v);
                float trans_vis = (ls.shadow_idx >= 0 && recv_shadows) ? mix(0.22 * ev.thin_gate, 1.0, vis) : 1.0;
                direct_sss += ev.beer_lambert * ev.lit_albedo * ev.sss_scatter_rgb
                    * (vec3(1.0) - F) * (coat_atten * back_align * ev.thin_gate * ev.sss_eff * kInvPi * 0.48)
                    * (ls.illuminance * trans_vis);
            }
            if (ev.fuzz_grazing > 1e-5) {
                float asperity_l = smoothstep(-0.25, 0.55, ndotl_macro);
                direct_sss += ev.fuzz_tint * (ev.fuzz_grazing * asperity_l * coat_atten * kInvPi) * lit_illum;
            }
        }
    }

    vec3 direct_total = direct_diffuse + direct_specular + direct_sss;
    vec3 indirect_total = ibl.diffuse + ibl.specular;
    vec3 final_rgb = direct_total + indirect_total + ev.extra_radiance;

    uint debug_mode = u_frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth) {
        final_rgb = eval_linear_depth_vis(u_frame, world_pos);
    } else if (debug_mode != kDebugViewFinal) {
        final_rgb = apply_debug_view_mode(
            debug_mode, final_rgb, ev.lit_albedo, ev.world_micro_n, ev.aa_rough, 0.0,
            combined_ao, direct_total, indirect_total, key_shadow_vis, direct_sss + ev.extra_radiance
        );
    }

    out_color = vec4(final_rgb, 1.0);
}
