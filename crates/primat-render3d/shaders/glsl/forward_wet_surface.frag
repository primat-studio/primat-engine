#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(std430, set = 1, binding = 4) readonly buffer MaterialsBlock {
    GpuWetSurfaceMaterial u_materials[];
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
    GpuWetSurfaceMaterial mat = u_materials[u_part.material_index_flags.x];
    bool has_aux = (u_part.material_index_flags.z != 0u);
    vec4 masks = has_aux ? clamp(v_color0, vec4(0.0), vec4(1.0)) : vec4(0.0);
    float secondary_mix = masks.g;
    float wetness = clamp(mat.wetness_relief_cavity.x, 0.0, 1.0);
    float cavity_exp = clamp(mat.wetness_relief_cavity.w, 0.05, 1.0);

    vec3 col = mix(mat.base_color_rough.rgb, mat.secondary_color_rough.rgb, secondary_mix);
    col *= mix(0.35, 1.0, cavity_exp);

    vec3 world_pos = v_world_pos;
    mat3 tbn = reconstruct_tbn_vectors(v_world_normal, v_world_tangent, v_world_bitangent, gl_FrontFacing);
    vec3 base_n = tbn[2];
    vec3 N = base_n;

    if (kSpecHasMicroRelief) {
        float relief_str = clamp(mat.wetness_relief_cavity.z, 0.0, 2.0);
        if (relief_str > 1e-3) {
            float micro = voronoi_cells_2d(v_uv0, 140.0) * 0.65 + (noise2d(v_uv0 * 320.0) - 0.5) * 0.35;
            N = perturb_normal_surface_gradient(world_pos, tbn, micro, 0.00042 * relief_str * cavity_exp);
        }
    }

    float base_rough = mix(mat.base_color_rough.w, mat.secondary_color_rough.w, secondary_mix);
    float roughness = apply_specular_aa(clamp(mix(base_rough, base_rough * 0.55, wetness), 0.05, 0.90), base_n);
    float reflectance = mix(0.38, 0.56, wetness * cavity_exp);
    vec3 f0 = vec3(compute_dielectric_f0(reflectance));
    float wet_coat = kSpecHasClearcoat ? clamp(wetness * cavity_exp * 0.75, 0.0, 0.90) : 0.0;
    float wet_coat_rough = clamp(mat.wetness_relief_cavity.y, 0.03, 0.45);
    float sss_strength = kSpecHasSubsurface ? clamp(mat.sss_color_strength.w, 0.0, 1.0) : 0.0;
    vec3 sss_color = mat.sss_color_strength.rgb * (0.45 * cavity_exp);

    vec3 V = camera_view_dir_world(u_frame, world_pos);
    ScreenAuxSample saux = sample_screen_aux(u_frame, u_screen_ao_tex, u_linear_clamp, gl_FragCoord.xy, N);
    float combined_ao = min(cavity_exp, saux.screen_ao);

    vec2 dfg;
    vec3 energy_comp;
    IblResult ibl = evaluate_ibl(
        u_frame, u_ibl_cube, u_dfg_lut, u_linear_clamp,
        N, V, saux.diffuse_normal, col, f0, 0.0, roughness,
        combined_ao, wet_coat, wet_coat_rough, dfg, energy_comp
    );

    float pre_exposure = u_frame.env_params.z;
    bool recv_shadows = (u_part.material_index_flags.w != 0u);
    int key_shadow_idx = (u_frame.key_light_dir_shadow.w >= -0.25) ? int(u_frame.key_light_dir_shadow.w + 0.5) : -1;

    vec3 direct_total = vec3(0.0);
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
            vis = eval_shadow_vis_vk(ls.shadow_idx, world_pos, base_n, ls.L, light.shadow_bias_normal_penumbra.z, gl_FragCoord.xy);
            if (ls.shadow_idx == key_shadow_idx) {
                vis = min(vis, saux.contact_shadow);
                key_shadow_vis = vis;
            }
        }
        vec3 lit_illum = ls.illuminance * vis;
        SurfaceShadingResult brdf = evaluate_direct_pbr(
            N, V, ls.L, col, f0, 0.0, roughness,
            energy_comp, wet_coat, wet_coat_rough, lit_illum
        );
        direct_total += brdf.diffuse + brdf.specular;
        if (kSpecHasSubsurface && sss_strength > 1e-3) {
            direct_sss += evaluate_subsurface_lobe(N, V, ls.L, sss_strength * 0.5, 10.5, sss_color, lit_illum);
        }
    }

    vec3 indirect_total = ibl.diffuse + ibl.specular;
    vec3 final_rgb = direct_total + direct_sss + indirect_total;

    uint debug_mode = u_frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth) {
        final_rgb = eval_linear_depth_vis(u_frame, world_pos);
    } else if (debug_mode != kDebugViewFinal) {
        final_rgb = apply_debug_view_mode(
            debug_mode, final_rgb, col, N, roughness, 0.0,
            combined_ao, direct_total, indirect_total, key_shadow_vis, direct_sss
        );
    }

    out_color = vec4(final_rgb, 1.0);
}
