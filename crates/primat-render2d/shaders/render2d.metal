#include <metal_stdlib>
using namespace metal;

#include "render2d_shared.h"

struct AnalyticVarying {
    float4 position [[position]];
    float2 px_pos;
    float2 uv;
    uint instance_id [[flat]];
};

vertex AnalyticVarying vs_analytic(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    constant Render2dUniforms& u [[buffer(0)]],
    const device AnalyticInstance* instances [[buffer(1)]]
) {
    float2 ndc;
    float2 px_pos;
    float2 uv;
    eval_analytic_vertex(vid, instances[iid], u.viewport_size_px, ndc, px_pos, uv);

    AnalyticVarying out;
    out.position = float4(ndc, 0.0, 1.0);
    out.px_pos = px_pos;
    out.uv = uv;
    out.instance_id = iid;
    return out;
}

fragment float4 fs_analytic(
    AnalyticVarying in [[stage_in]],
    constant Render2dUniforms& u [[buffer(0)]],
    const device AnalyticInstance* instances [[buffer(1)]],
    const device float4* clip_chain [[buffer(2)]],
    texture2d<float> src_tex [[texture(0)]],
    texture2d<float> grad_lut [[texture(1)]],
    sampler samp [[sampler(0)]]
) {
    float2 px_pos = in.position.xy;
    AnalyticInstance inst = instances[in.instance_id];
    float coverage = eval_analytic_shape_coverage(inst, px_pos);

    uint chain_start = (inst.kind_flags.z >> 8u) & 0xFFFFu;
    uint chain_count = (inst.kind_flags.z >> 24u) & 0xFFu;
    R2D_EVAL_CLIP_CHAIN(coverage, px_pos, clip_chain, chain_start, chain_count);

    if (coverage <= 1e-4) {
        discard_fragment();
    }

    float4 col = eval_paint_color(
        inst,
        px_pos,
        in.uv,
        src_tex,
        samp,
        grad_lut,
        samp,
        u.extra1.x,
        u.lut_height
    );
    return col * coverage;
}

// ============================================================================
// Tessellated Vector Path Pipeline (1x & 4x MSAA + Fragment Gradients & Clips)
// ============================================================================

struct PathVarying {
    float4 position [[position]];
    float2 px_pos;
    float2 uv;
    float4 color_linear;
};

vertex PathVarying vs_path(
    uint vid [[vertex_id]],
    constant Render2dUniforms& u [[buffer(0)]],
    const device PathVertex* verts [[buffer(1)]]
) {
    PathVertex v = verts[vid];
    float2 ndc = eval_px_to_ndc(v.pos_px, u.viewport_size_px);

    PathVarying out;
    out.position = float4(ndc, 0.0, 1.0);
    out.px_pos = v.pos_px;
    out.uv = v.uv;
    out.color_linear = v.color_linear;
    return out;
}

fragment float4 fs_path_direct(
    PathVarying in [[stage_in]],
    constant Render2dUniforms& u [[buffer(0)]],
    constant PathPaintUniforms& pp [[buffer(1)]],
    const device float4* clip_chain [[buffer(2)]],
    texture2d<float> grad_lut [[texture(0)]],
    sampler samp [[sampler(0)]]
) {
    float2 px_pos = in.position.xy;
    float clip_cov = 1.0;
    if (u.global_clip_px.z > 0.0 && u.global_clip_px.w > 0.0) {
        clip_cov *= eval_rounded_clip_coverage(px_pos, u.global_clip_px, u.extra0);
    }
    R2D_EVAL_CLIP_CHAIN(clip_cov, px_pos, clip_chain, pp.kind_flags.x, pp.kind_flags.z);
    if (clip_cov <= 1e-4) {
        discard_fragment();
    }

    uint mode = pp.kind_flags.y;
    float4 col = (mode == PAINT_SOLID)
        ? in.color_linear
        : eval_gradient_paint(
              mode,
              pp.color0_linear,
              pp.color1_linear,
              pp.grad_params,
              pp.kind_flags.w,
              px_pos,
              grad_lut,
              samp,
              u.extra1.x,
              u.lut_height
          );
    return col * clip_cov;
}

// ============================================================================
// Separable Bounded Gaussian Blur Pass (Horizontal / Vertical) (§5.4)
// ============================================================================

struct BlurVarying {
    float4 position [[position]];
    float2 uv;
};

vertex BlurVarying vs_fullscreen(uint vid [[vertex_id]]) {
    float2 pos;
    float2 uv;
    eval_fullscreen_vertex(vid, pos, uv);

    BlurVarying out;
    out.position = float4(pos, 0.0, 1.0);
    out.uv = uv;
    return out;
}

fragment float4 fs_gaussian_blur(
    BlurVarying in [[stage_in]],
    constant BlurParams& p [[buffer(0)]],
    texture2d<float> src_tex [[texture(0)]],
    sampler samp [[sampler(0)]]
) {
    return eval_gaussian_blur(in.uv, p, src_tex, samp);
}
