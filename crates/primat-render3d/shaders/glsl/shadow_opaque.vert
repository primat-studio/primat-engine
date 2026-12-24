#version 460
#extension GL_EXT_samplerless_texture_functions : enable

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(push_constant) uniform ShadowPush {
    ShadowPassUniforms shadow_pass;
} u_pc;

void main() {
    uint vid = uint(gl_VertexIndex);
    GpuBaseVertex v = u_base_verts[vid];
    vec3 world_pos = (u_part.world_mat * vec4(v.pos_pad.xyz, 1.0)).xyz;

    if (kSpecHasVertexDisplacement && u_part.material_index_flags.z != 0u) {
        GpuAuxVertex aux = u_aux_verts[vid];
        float disp_m = 0.0;
        R3D_EVAL_TISSUE_VERTEX_DISPLACEMENT(
            u_vs_tissue_mats[u_part.material_index_flags.x], aux.attr0, v.color0, v.uv1, disp_m
        );
        if (disp_m > 1e-6) {
            vec3 world_n = safe_norm3(
                (u_part.normal_mat * vec4(v.normal_pad.xyz, 0.0)).xyz,
                vec3(0.0, 1.0, 0.0)
            );
            world_pos += world_n * disp_m;
        }
    }

    gl_Position = u_pc.shadow_pass.light_view_proj * vec4(world_pos, 1.0);
}
