#version 460
#define R2D_FRAGMENT_STAGE 1
#include "render2d_shared.h"

layout(std140, set = 0, binding = 0) uniform Render2dUniformsBlock {
    Render2dUniforms u;
};

layout(std140, set = 0, binding = 2) uniform PathPaintUniformsBlock {
    PathPaintUniforms pp;
};

layout(std430, set = 0, binding = 3) readonly buffer ClipChainBuffer {
    vec4 clip_chain[];
};

layout(set = 0, binding = 4) uniform sampler2D u_grad_lut;

layout(location = 0) in vec2 v_px_pos;
layout(location = 1) in vec2 v_uv;
layout(location = 2) in vec4 v_color_linear;

layout(location = 0) out vec4 out_color;

void main() {
    vec2 px_pos = gl_FragCoord.xy;
    float clip_cov = 1.0;
    if (u.global_clip_px.z > 0.0 && u.global_clip_px.w > 0.0) {
        clip_cov *= eval_rounded_clip_coverage(px_pos, u.global_clip_px, u.extra0);
    }
    R2D_EVAL_CLIP_CHAIN(clip_cov, px_pos, clip_chain, pp.kind_flags.x, pp.kind_flags.z);
    if (clip_cov <= 1e-4) {
        out_color = vec4(0.0);
        return;
    }

    uint mode = pp.kind_flags.y;
    vec4 col = (mode == PAINT_SOLID)
        ? v_color_linear
        : eval_gradient_paint(
              mode,
              pp.color0_linear,
              pp.color1_linear,
              pp.grad_params,
              pp.kind_flags.w,
              px_pos,
              u_grad_lut,
              u.extra1.x,
              u.lut_height
          );
    out_color = col * clip_cov;
}
