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
    vec3 N = safe_norm3(v_world_normal, vec3(0.0, 1.0, 0.0));
    if (!gl_FrontFacing) {
        N = -N;
    }
    vec3 V = camera_view_dir_world(u_frame, v_world_pos);
    float rim = pow(clamp(1.0 - abs(dot(N, V)), 0.0, 1.0), 2.5);
    vec3 base = vec3(0.026, 0.030, 0.038) + vec3(0.035, 0.050, 0.068) * rim;
    out_color = vec4(base, 1.0);
}
