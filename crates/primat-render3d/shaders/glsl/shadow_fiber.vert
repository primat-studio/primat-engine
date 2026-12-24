#version 460
#extension GL_EXT_samplerless_texture_functions : enable

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(push_constant) uniform ShadowPush {
    ShadowPassUniforms shadow_pass;
} u_pc;

layout(location = 0) out vec4 v_color0;
layout(location = 1) out vec2 v_uv0;
layout(location = 2) out vec2 v_uv1;
layout(location = 3) out vec3 v_cov_diam;

void main() {
    uint vid = uint(gl_VertexIndex);
    GpuBaseVertex v = u_base_verts[vid];
    vec3 world_pos = (u_part.world_mat * vec4(v.pos_pad.xyz, 1.0)).xyz;
    vec3 world_n = safe_norm3((u_part.normal_mat * vec4(v.normal_pad.xyz, 0.0)).xyz, vec3(0.0, 1.0, 0.0));

    int profile_id_v = int(floor(max(v.uv1.y, 0.0) + 1e-4));
    if (profile_id_v == 13 || profile_id_v == 12) {
        gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
        v_color0 = vec4(0.0);
        v_uv0 = vec2(0.0);
        v_uv1 = vec2(0.0);
        v_cov_diam = vec3(0.0);
        return;
    }
    if (profile_id_v >= 10 && profile_id_v != 11) {
        float root_t = 1.0 - smoothstep(0.0, 0.14, clamp(v.uv0.y, 0.0, 1.0));
        float root_clear_m = (profile_id_v == 10) ? 0.00004 : 0.00014;
        world_pos += world_n * (root_t * root_clear_m);
    }

    vec4 tw = (u_part.material_index_flags.z != 0u) ? u_aux_verts[vid].attr0 : vec4(0.0, -1.0, 0.0, 0.0);
    mat3 world_rot = mat3(u_part.world_mat[0].xyz, u_part.world_mat[1].xyz, u_part.world_mat[2].xyz);
    vec3 T_w = safe_norm3(world_rot * tw.xyz, vec3(0.0, -1.0, 0.0));

    bool is_ortho = (u_pc.shadow_pass.light_dir_or_pos_ortho.w > 0.5);
    vec3 obs = is_ortho
        ? safe_norm3(-u_pc.shadow_pass.light_dir_or_pos_ortho.xyz, vec3(0.0, 1.0, 0.0))
        : u_pc.shadow_pass.light_dir_or_pos_ortho.xyz;

    float inv_map_sz = (u_pc.shadow_pass.params.w > 1e-6) ? u_pc.shadow_pass.params.w : (1.0 / 2048.0);
    float proj_row0_len = max(
        length(vec3(u_pc.shadow_pass.light_view_proj[0].x, u_pc.shadow_pass.light_view_proj[1].x, u_pc.shadow_pass.light_view_proj[2].x)),
        0.10
    );
    float texel_scale = (2.0 / proj_row0_len) * inv_map_sz;

    FiberVertexExpansion exp_res = eval_cylindrical_fiber_expansion(
        world_pos, T_w, tw.w, v.uv1, obs, is_ortho, texel_scale, 1.18, world_n, false
    );

    gl_Position = u_pc.shadow_pass.light_view_proj * vec4(exp_res.world_pos, 1.0);
    v_color0 = v.color0;
    v_uv0 = v.uv0;
    v_uv1 = v.uv1;
    v_cov_diam = vec3(exp_res.subpixel_coverage, exp_res.optical_diameter_px, exp_res.raster_diameter_px);
}
