#version 460
#extension GL_EXT_samplerless_texture_functions : enable

#include "compositional_shared.h"

layout(std140, set = 0, binding = 0) uniform FrameUniformBlock {
    FrameUniforms u_frame;
};
layout(std430, set = 0, binding = 4) readonly buffer VsTissueMatsBlock {
    GpuComposableTissueMaterial u_vs_tissue_mats[];
};
layout(std140, set = 1, binding = 0) uniform PartUniformBlock {
    PartUniforms u_part;
};
layout(std430, set = 1, binding = 1) readonly buffer BaseVertsBlock {
    GpuBaseVertex u_base_verts[];
};
layout(std430, set = 1, binding = 2) readonly buffer AuxVertsBlock {
    GpuAuxVertex u_aux_verts[];
};
layout(std430, set = 1, binding = 3) readonly buffer WireIndexBlock {
    uint u_index_words[];
};

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_world_normal;
layout(location = 2) out vec3 v_bary;

void main() {
    uint vid = uint(gl_VertexIndex);
    uint vi;
    if ((u_part.light_slice_and_ids.w & kPartFlagIndexU16) != 0u) {
        uint word = u_index_words[vid >> 1u];
        vi = ((vid & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
    } else {
        vi = u_index_words[vid];
    }

    GpuBaseVertex v = u_base_verts[vi];
    vec3 world_pos = (u_part.world_mat * vec4(v.pos_pad.xyz, 1.0)).xyz;
    vec3 world_n = safe_norm3((u_part.normal_mat * vec4(v.normal_pad.xyz, 0.0)).xyz, vec3(0.0, 1.0, 0.0));

    if (u_part.material_index_flags.z != 0u && kSpecHasVertexDisplacement) {
        GpuAuxVertex a = u_aux_verts[vi];
        float disp_m = 0.0;
        R3D_EVAL_TISSUE_VERTEX_DISPLACEMENT(
            u_vs_tissue_mats[u_part.material_index_flags.x], a.attr0, v.color0, v.uv1, disp_m
        );
        if (disp_m > 1e-6) {
            world_pos += world_n * disp_m;
        }
    }

    uint corner = vid % 3u;
    gl_Position = u_frame.view_proj * vec4(world_pos, 1.0);
    v_world_pos = world_pos;
    v_world_normal = world_n;
    v_bary = (corner == 0u) ? vec3(1.0, 0.0, 0.0)
           : ((corner == 1u) ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0));
}
