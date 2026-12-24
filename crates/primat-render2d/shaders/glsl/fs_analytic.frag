#version 460
#define R2D_FRAGMENT_STAGE 1
#include "render2d_shared.h"

layout(std140, set = 0, binding = 0) uniform Render2dUniformsBlock {
    Render2dUniforms u;
};

layout(std430, set = 0, binding = 1) readonly buffer AnalyticInstanceBuffer {
    AnalyticInstance instances[];
};

layout(std430, set = 0, binding = 2) readonly buffer ClipChainBuffer {
    vec4 clip_chain[];
};

layout(set = 0, binding = 3) uniform sampler2D u_src_tex;
layout(set = 0, binding = 4) uniform sampler2D u_grad_lut;

layout(location = 0) in vec2 v_px_pos;
layout(location = 1) in vec2 v_uv;
layout(location = 2) flat in uint v_instance_id;

layout(location = 0) out vec4 out_color;

void main() {
    vec2 px_pos = gl_FragCoord.xy;
    AnalyticInstance inst = instances[v_instance_id];
    float coverage = eval_analytic_shape_coverage(inst, px_pos);

    uint chain_start = (inst.kind_flags.z >> 8u) & 0xFFFFu;
    uint chain_count = (inst.kind_flags.z >> 24u) & 0xFFu;
    R2D_EVAL_CLIP_CHAIN(coverage, px_pos, clip_chain, chain_start, chain_count);

    if (coverage <= 1e-4) {
        out_color = vec4(0.0);
        return;
    }

    vec4 col = eval_paint_color(
        inst,
        px_pos,
        v_uv,
        u_src_tex,
        u_grad_lut,
        u.extra1.x,
        u.lut_height
    );
    out_color = col * coverage;
}
