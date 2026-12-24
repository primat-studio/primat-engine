#version 460
#extension GL_EXT_samplerless_texture_functions : enable

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(location = 0) out vec4 v_curr_clip_unjit;
layout(location = 1) out vec4 v_prev_clip_unjit;
layout(location = 2) out vec3 v_world_normal;
layout(location = 3) out vec2 v_uv0;
layout(location = 4) out vec2 v_uv1;
layout(location = 5) out vec2 v_aux_params;

void main() {
    uint vid = uint(gl_VertexIndex);
    GpuBaseVertex v = u_base_verts[vid];
    GpuBaseVertex pv = u_prev_base_verts[vid];
    vec3 center_w = (u_part.world_mat * vec4(v.pos_pad.xyz, 1.0)).xyz;
    vec3 prev_center_w = (u_part.prev_world_mat * vec4(pv.pos_pad.xyz, 1.0)).xyz;
    vec3 world_n = safe_norm3((u_part.normal_mat * vec4(v.normal_pad.xyz, 0.0)).xyz, vec3(0.0, 1.0, 0.0));
    vec3 prev_n = safe_norm3((u_part.prev_world_mat * vec4(pv.normal_pad.xyz, 0.0)).xyz, world_n);

    int profile_id_v = int(floor(max(v.uv1.y, 0.0) + 1e-4));
    if (profile_id_v >= 10) {
        float root_t = 1.0 - smoothstep(0.0, 0.14, clamp(v.uv0.y, 0.0, 1.0));
        float root_clear_m = (profile_id_v == 12) ? 0.00042 : ((profile_id_v == 11) ? 0.00028 : 0.00018);
        center_w += world_n * (root_t * root_clear_m);
        prev_center_w += prev_n * (root_t * root_clear_m);
    }

    vec4 tw = (u_part.material_index_flags.z != 0u) ? u_aux_verts[vid].attr0 : vec4(0.0, -1.0, 0.0, 0.0);
    mat3 world_rot = mat3(u_part.world_mat[0].xyz, u_part.world_mat[1].xyz, u_part.world_mat[2].xyz);
    vec3 T_w = safe_norm3(world_rot * tw.xyz, vec3(0.0, -1.0, 0.0));

    bool is_ortho = is_ortho_projection(u_frame);
    vec3 cam_pos_or_fwd = is_ortho
        ? safe_norm3(vec3(u_frame.view_mat[0][2], u_frame.view_mat[1][2], u_frame.view_mat[2][2]), vec3(0.0, 0.0, 1.0))
        : u_frame.camera_pos_fov.xyz;
    float px_world_scale = is_ortho
        ? ((2.0 / max(abs(u_frame.proj_mat[1][1]), 1e-5)) * u_frame.viewport_size_inv.w)
        : (2.0 * tan(u_frame.camera_pos_fov.w * 0.5) * u_frame.viewport_size_inv.w);

    FiberVertexExpansion exp_res = eval_cylindrical_fiber_expansion(
        center_w, T_w, tw.w, v.uv1, cam_pos_or_fwd, is_ortho, px_world_scale, 1.65, world_n, false
    );
    bool collapse_to_axis = (profile_id_v == 13) || (profile_id_v >= 10 && exp_res.optical_diameter_px < 0.90);
    vec3 delta_exp = collapse_to_axis ? vec3(0.0) : (exp_res.world_pos - center_w);
    vec3 world_pos = center_w + delta_exp;
    vec3 prev_world_pos = prev_center_w + delta_exp;

    gl_Position = u_frame.view_proj * vec4(world_pos, 1.0);
    v_curr_clip_unjit = u_frame.unjittered_view_proj * vec4(world_pos, 1.0);
    v_prev_clip_unjit = u_frame.prev_view_proj * vec4(prev_world_pos, 1.0);
    v_world_normal = world_n;
    v_uv0 = v.uv0;
    v_uv1 = vec2(exp_res.subpixel_coverage, v.uv1.y);
    v_aux_params = vec2(exp_res.optical_diameter_px, exp_res.raster_diameter_px);
}
