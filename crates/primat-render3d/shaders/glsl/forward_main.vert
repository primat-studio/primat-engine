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
    vec3 world_pos = (u_part.world_mat * vec4(v.pos_pad.xyz, 1.0)).xyz;
    vec3 world_n = safe_norm3((u_part.normal_mat * vec4(v.normal_pad.xyz, 0.0)).xyz, vec3(0.0, 1.0, 0.0));

    vec4 aux0 = vec4(0.0);
    vec4 aux1 = vec4(0.0);
    if (u_part.material_index_flags.z != 0u) {
        GpuAuxVertex a = u_aux_verts[vid];
        aux0 = a.attr0;
        aux1 = a.attr1;
        if (kSpecHasVertexDisplacement) {
            float disp_m = 0.0;
            R3D_EVAL_TISSUE_VERTEX_DISPLACEMENT(
                u_vs_tissue_mats[u_part.material_index_flags.x], aux0, v.color0, v.uv1, disp_m
            );
            if (disp_m > 1e-6) {
                world_pos += world_n * disp_m;
            }
        }
    }

    mat3 world_lin = mat3(u_part.world_mat[0].xyz, u_part.world_mat[1].xyz, u_part.world_mat[2].xyz);
    vec3 raw_t = world_lin * v.tangent_w.xyz;
    vec3 ortho_t = raw_t - world_n * dot(world_n, raw_t);
    vec3 world_t;
    vec3 world_b;
    if (dot(ortho_t, ortho_t) > 1e-10) {
        world_t = normalize(ortho_t);
        float hand = (v.tangent_w.w < 0.0) ? -1.0 : 1.0;
        if ((u_part.light_slice_and_ids.w & kPartFlagMirroredWinding) != 0u) {
            hand = -hand;
        }
        world_b = cross(world_n, world_t) * hand;
    } else {
        build_orthonormal_basis(world_n, world_t, world_b);
    }

    gl_Position = u_frame.view_proj * vec4(world_pos, 1.0);
    v_world_pos = world_pos;
    v_world_normal = world_n;
    v_world_tangent = world_t;
    v_world_bitangent = world_b;
    v_color0 = v.color0;
    v_uv0 = v.uv0;
    v_uv1 = v.uv1;
    v_aux0 = aux0;
    v_aux1 = aux1;
}
