#version 460
#extension GL_EXT_samplerless_texture_functions : enable

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_world_normal;
layout(location = 2) out vec3 v_world_tangent;
layout(location = 3) out vec3 v_world_bitangent;
layout(location = 4) out vec4 v_color0;
layout(location = 5) out vec2 v_uv0;
layout(location = 6) out vec2 v_uv1;
layout(location = 7) out vec4 v_aux0;
layout(location = 8) out vec4 v_aux1;

void main() {
    uint vid = uint(gl_VertexIndex);
    GpuBaseVertex v = u_base_verts[vid];
    vec3 center_w = (u_part.world_mat * vec4(v.pos_pad.xyz, 1.0)).xyz;
    vec3 world_n = safe_norm3((u_part.normal_mat * vec4(v.normal_pad.xyz, 0.0)).xyz, vec3(0.0, 1.0, 0.0));

    int profile_id_v = int(floor(max(v.uv1.y, 0.0) + 1e-4));
    if (profile_id_v >= 10 && profile_id_v != 11) {
        float root_t = 1.0 - smoothstep(0.0, 0.14, clamp(v.uv0.y, 0.0, 1.0));
        float root_clear_m = (profile_id_v == 12) ? 0.00036 : ((profile_id_v == 10) ? 0.00004 : 0.00014);
        center_w += world_n * (root_t * root_clear_m);
    }

    vec4 tw = (u_part.material_index_flags.z != 0u) ? u_aux_verts[vid].attr0 : vec4(0.0, -1.0, 0.0, 0.0);
    mat3 world_lin = mat3(u_part.world_mat[0].xyz, u_part.world_mat[1].xyz, u_part.world_mat[2].xyz);
    vec3 T_w = safe_norm3(world_lin * tw.xyz, vec3(0.0, -1.0, 0.0));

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
    uint dbg = u_frame.light_count_shadow_count_debug_mode_flags.z;
    bool is_opaque_dbg = (dbg == kDebugViewFiberGeometry)
        || (dbg == kDebugViewFiberCoverage)
        || (dbg == kDebugViewFiberStrandId);
    bool collapse_axis = !is_opaque_dbg
        && (exp_res.profile_id == 13 || (exp_res.profile_id >= 10 && exp_res.optical_diameter_px < 0.90));
    vec3 world_pos = collapse_axis ? center_w : exp_res.world_pos;

    vec3 ortho_t = T_w - world_n * dot(world_n, T_w);
    vec3 world_t;
    vec3 world_b;
    if (dot(ortho_t, ortho_t) > 1e-10) {
        world_t = normalize(ortho_t);
        world_b = cross(world_n, world_t);
    } else {
        build_orthonormal_basis(world_n, world_t, world_b);
    }

    gl_Position = u_frame.view_proj * vec4(world_pos, 1.0);
    v_world_pos = world_pos;
    v_world_normal = world_n;
    v_world_tangent = world_t;
    v_world_bitangent = exp_res.side_vec;
    v_color0 = v.color0;
    v_uv0 = v.uv0;
    v_uv1 = v.uv1;
    v_aux0 = vec4(T_w, exp_res.subpixel_coverage);
    v_aux1 = vec4(exp_res.optical_diameter_px, exp_res.raster_diameter_px, exp_res.strand_seed, tw.w);
}
