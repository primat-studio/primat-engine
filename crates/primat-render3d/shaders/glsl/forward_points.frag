#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"

layout(location = 0) in vec2 v_local_xy;
layout(location = 1) in vec3 v_color_rgb;

layout(location = 0) out vec4 out_color;

void main() {
    float r = length(v_local_xy);
    if (r > 1.0) {
        r3d_discard();
    }
    float aa = 1.0 - smoothstep(0.65, 1.0, r);
    out_color = vec4(v_color_rgb * aa, 1.0);
}
