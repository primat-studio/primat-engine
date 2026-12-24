#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "tonemap_shared.h"

layout(std140, set = 0, binding = 0) uniform FrameBlock {
    FrameUniforms u_frame;
};
layout(set = 0, binding = 1) uniform texture2D scene_hdr;
layout(set = 0, binding = 2) uniform texture2D bloom_tex;
layout(set = 0, binding = 3) uniform texture2D dof_tex;
layout(set = 0, binding = 4) uniform texture2D velocity_tex;
layout(set = 0, binding = 5) uniform sampler linear_clamp;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    ivec2 sz = textureSize(scene_hdr, 0);
    vec2 hdr_inv = vec2(
        1.0 / float(max(sz.x, 1)),
        1.0 / float(max(sz.y, 1))
    );
    out_color = evaluate_post_tonemap_shared(
        u_frame, scene_hdr, bloom_tex, dof_tex, velocity_tex, linear_clamp,
        v_uv, gl_FragCoord.xy, hdr_inv
    );
}
