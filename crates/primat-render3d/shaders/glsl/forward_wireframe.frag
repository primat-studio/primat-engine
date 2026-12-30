#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec3 v_bary;

layout(location = 0) out vec4 out_color;

void main() {
    vec3 N = safe_norm3(v_world_normal, vec3(0.0, 1.0, 0.0));
    if (!gl_FrontFacing) {
        N = -N;
    }
    vec3 V = camera_view_dir_world(u_frame, v_world_pos);
    float hemi = clamp(dot(N, safe_norm3(V + vec3(0.25, 0.45, 0.25), V)) * 0.5 + 0.5, 0.0, 1.0);
    vec3 fill_rgb = mix(vec3(0.030, 0.036, 0.046), vec3(0.085, 0.098, 0.118), hemi);

    uint mat_class = u_part.material_index_flags.y;
    vec3 line_rgb = vec3(0.68, 0.84, 0.98);
    if (mat_class == kMatClassMineralizedWet) {
        line_rgb = vec3(0.96, 0.86, 0.54);
    } else if (mat_class == kMatClassRefractiveChamber) {
        line_rgb = vec3(0.46, 0.90, 0.98);
    } else if (mat_class == kMatClassFiber) {
        line_rgb = vec3(0.76, 0.68, 0.54);
    }

    vec3 d = max(r3d_fwidth(v_bary), vec3(1e-5));
    vec3 a3 = smoothstep(vec3(0.0), d * 1.25, v_bary);
    float edge = 1.0 - min(a3.x, min(a3.y, a3.z));

    out_color = vec4(mix(fill_rgb, line_rgb, edge), 1.0);
}
