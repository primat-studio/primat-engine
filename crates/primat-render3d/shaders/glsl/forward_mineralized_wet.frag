#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(std430, set = 1, binding = 4) readonly buffer MaterialsBlock {
    GpuMineralizedWetMaterial u_materials[];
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
    GpuMineralizedWetMaterial mat = u_materials[u_part.material_index_flags.x];
    vec3 world_pos = v_world_pos;
    mat3 tbn = reconstruct_tbn_vectors(v_world_normal, v_world_tangent, v_world_bitangent, gl_FrontFacing);
    vec3 base_n = tbn[2];
    vec3 V = camera_view_dir_world(u_frame, world_pos);

    MineralizedWetEval ev = eval_mineralized_wet_surface(mat, world_pos, tbn, v_color0, v_uv0, v_uv1);
    ScreenAuxSample saux = sample_screen_aux(u_frame, u_screen_ao_tex, u_linear_clamp, gl_FragCoord.xy, ev.N);
    float combined_ao = min(ev.mat_ao, saux.screen_ao);

    vec2 dfg;
    vec3 energy_comp;
    IblResult ibl = evaluate_ibl(
        u_frame, u_ibl_cube, u_dfg_lut, u_linear_clamp,
        ev.N, V, saux.diffuse_normal, ev.albedo, ev.f0, 0.0, ev.roughness,
        combined_ao, ev.wet_coat, ev.wet_coat_rough, dfg, energy_comp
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
            ev.N, V, ls.L, ev.albedo, ev.f0, 0.0, ev.roughness,
            energy_comp, ev.wet_coat, ev.wet_coat_rough, lit_illum
        );
        direct_total += brdf.diffuse + brdf.specular;
        if (kSpecHasSubsurface) {
            direct_sss += evaluate_subsurface_lobe(ev.N, V, ls.L, ev.thickness, 10.5, ev.subsurface_color, lit_illum);
        }
    }

    vec3 indirect_total = ibl.diffuse + ibl.specular;
    vec3 final_rgb = direct_total + direct_sss + indirect_total;

    uint debug_mode = u_frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth) {
        final_rgb = eval_linear_depth_vis(u_frame, world_pos);
    } else if (debug_mode != kDebugViewFinal) {
        final_rgb = apply_debug_view_mode(
            debug_mode, final_rgb, ev.albedo, ev.N, ev.roughness, 0.0,
            combined_ao, direct_total, indirect_total, key_shadow_vis, direct_sss
        );
    }

    out_color = vec4(final_rgb, 1.0);
}
