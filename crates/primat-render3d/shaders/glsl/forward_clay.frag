#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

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
    uint mat_class = u_part.material_index_flags.y;
    vec3 N;
    vec3 clay_albedo;
    if (mat_class == kMatClassFiber) {
        float cross_u = clamp(v_uv0.x, 0.0, 1.0) * 2.0 - 1.0;
        if (abs(cross_u) > 0.92) {
            r3d_discard();
        }
        vec3 side_w = safe_norm3(v_world_bitangent, vec3(1.0, 0.0, 0.0));
        vec3 base_n = safe_norm3(v_world_normal, vec3(0.0, 1.0, 0.0));
        float z_cyl = sqrt(max(1.0 - cross_u * cross_u, 0.0));
        N = safe_norm3(side_w * cross_u + base_n * z_cyl, base_n);
        clay_albedo = vec3(0.28, 0.26, 0.24);
    } else {
        mat3 tbn = reconstruct_tbn_vectors(v_world_normal, v_world_tangent, v_world_bitangent, gl_FrontFacing);
        N = tbn[2];
        clay_albedo = (mat_class == kMatClassMineralizedWet)
            ? vec3(0.45, 0.43, 0.40)
            : vec3(0.38, 0.36, 0.34);
    }

    vec3 V = camera_view_dir_world(u_frame, v_world_pos);
    float aa_rough = apply_specular_aa(0.50, N);
    vec3 f0 = vec3(0.036);

    ScreenAuxSample saux = sample_screen_aux(u_frame, u_screen_ao_tex, u_linear_clamp, gl_FragCoord.xy, N);

    vec2 dfg;
    vec3 energy_comp;
    IblResult ibl = evaluate_ibl(
        u_frame, u_ibl_cube, u_dfg_lut, u_linear_clamp,
        N, V, saux.diffuse_normal, clay_albedo, f0, 0.0, aa_rough,
        saux.screen_ao, 0.0, 0.5, dfg, energy_comp
    );

    float pre_exposure = u_frame.env_params.z;
    bool recv_shadows = (u_part.material_index_flags.w != 0u);
    int key_shadow_idx = (u_frame.key_light_dir_shadow.w >= -0.25) ? int(u_frame.key_light_dir_shadow.w + 0.5) : -1;

    vec3 direct_total = vec3(0.0);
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
            vis = eval_shadow_vis_vk(ls.shadow_idx, v_world_pos, N, ls.L, light.shadow_bias_normal_penumbra.z, gl_FragCoord.xy);
            if (ls.shadow_idx == key_shadow_idx) {
                vis = min(vis, saux.contact_shadow);
            }
        }
        SurfaceShadingResult brdf = evaluate_direct_pbr(
            N, V, ls.L, clay_albedo, f0, 0.0, aa_rough,
            energy_comp, 0.0, 0.5, ls.illuminance * vis
        );
        direct_total += brdf.diffuse + brdf.specular;
    }

    out_color = vec4(direct_total + ibl.diffuse + ibl.specular, 1.0);
}
