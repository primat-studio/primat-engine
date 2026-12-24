#version 460
#extension GL_EXT_samplerless_texture_functions : enable

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(push_constant) uniform ShadowPush {
    ShadowPassUniforms shadow_pass;
} u_pc;

layout(location = 0) out vec4 v_color0;
layout(location = 1) out vec2 v_uv0;

void main() {
    uint vid = uint(gl_VertexIndex);
    GpuBaseVertex v = u_base_verts[vid];
    vec3 world_pos = (u_part.world_mat * vec4(v.pos_pad.xyz, 1.0)).xyz;

    gl_Position = u_pc.shadow_pass.light_view_proj * vec4(world_pos, 1.0);
    v_color0 = v.color0;
    v_uv0 = v.uv0;
}
