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
    vec3 N = safe_norm3(v_world_normal, vec3(0.0, 1.0, 0.0));
    vec3 V = camera_view_dir_world(u_frame, v_world_pos);
    float ndotv = clamp(abs(dot(N, V)), 0.0, 1.0);
    float rim = pow(max(1.0 - ndotv, 0.0), 2.15);

    vec3 rgb;
    if (mat_class == kMatClassMineralizedWet) {
        rgb = vec3(1.00, 0.78, 0.40) * (rim * 0.42 + 0.065);
    } else if (mat_class == kMatClassRefractiveChamber) {
        rgb = vec3(0.42, 0.85, 1.00) * (rim * 0.34 + 0.045);
    } else if (mat_class == kMatClassDielectricShell) {
        rgb = vec3(0.30, 0.68, 0.90) * (rim * 0.14 + 0.010);
    } else if (mat_class == kMatClassFiber) {
        float cross_u = clamp(v_uv0.x, 0.0, 1.0) * 2.0 - 1.0;
        float cov = clamp(1.0 - cross_u * cross_u, 0.0, 1.0);
        rgb = vec3(0.45, 0.42, 0.40) * (0.018 * cov);
    } else {
        rgb = vec3(0.28, 0.68, 0.94) * (rim * 0.22 + 0.020);
    }
    out_color = vec4(rgb, 1.0);
}
