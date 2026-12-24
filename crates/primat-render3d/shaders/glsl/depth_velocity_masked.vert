#version 460
#extension GL_EXT_samplerless_texture_functions : enable

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(location = 0) out vec4  v_curr_clip_unjit;
layout(location = 1) out vec4  v_prev_clip_unjit;
layout(location = 2) out vec3  v_world_normal;
layout(location = 3) out vec4  v_color0;
layout(location = 4) out vec2  v_uv0;
layout(location = 5) out float v_roughness_hint;

void main() {
    uint vid = uint(gl_VertexIndex);
    GpuBaseVertex v = u_base_verts[vid];
    GpuBaseVertex pv = u_prev_base_verts[vid];
    vec3 world_pos = (u_part.world_mat * vec4(v.pos_pad.xyz, 1.0)).xyz;
    vec3 prev_world_pos = (u_part.prev_world_mat * vec4(pv.pos_pad.xyz, 1.0)).xyz;
    vec3 world_n = safe_norm3((u_part.normal_mat * vec4(v.normal_pad.xyz, 0.0)).xyz, vec3(0.0, 1.0, 0.0));

    uint mat_class = u_part.material_index_flags.y;
    gl_Position = u_frame.view_proj * vec4(world_pos, 1.0);
    v_curr_clip_unjit = u_frame.unjittered_view_proj * vec4(world_pos, 1.0);
    v_prev_clip_unjit = u_frame.prev_view_proj * vec4(prev_world_pos, 1.0);
    v_world_normal = world_n;
    v_color0 = v.color0;
    v_uv0 = v.uv0;
    v_roughness_hint = (mat_class == kMatClassUnlit) ? 1.0 : 0.35;
}
