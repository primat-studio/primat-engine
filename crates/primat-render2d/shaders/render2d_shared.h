#ifndef PRIMAT_RENDER2D_SHARED_H
#define PRIMAT_RENDER2D_SHARED_H

#ifdef __METAL_VERSION__
#define R2D_INLINE inline
#define R2D_CONST constant
#define R2D_OUT(T) thread T&
#define r2d_select3_le(f_val, t_val, a, b) select((f_val), (t_val), (a) <= (b))
#define r2d_any_gt4(a, b) any((a) > (b))
#define R2D_TEX2D_PARAM(tex, samp) texture2d<float> tex, sampler samp
#define R2D_TEX2D_ARG(tex, samp) tex, samp
#define R2D_SAMPLE(tex, samp, uv) (tex).sample((samp), (uv))
#define R2D_TEX_SIZE(tex) int2(int(max((tex).get_width(), 1u)), int(max((tex).get_height(), 1u)))
#define R2D_TEX_FETCH(tex, coord) (tex).read(uint2(coord))

inline float2 r2d_unpack_half2(uint bits) {
    half2 h = as_type<half2>(bits);
    return float2(float(h.x), float(h.y));
}

inline float r2d_uint_bits_to_float(uint bits) {
    return as_type<float>(bits);
}
#else
#define R2D_INLINE
#define R2D_CONST const
#define R2D_OUT(T) out T
#define float2 vec2
#define float3 vec3
#define float4 vec4
#define int2 ivec2
#define uint2 uvec2
#define uint4 uvec4
#define r2d_select3_le(f_val, t_val, a, b) mix((f_val), (t_val), lessThanEqual((a), (b)))
#define r2d_any_gt4(a, b) any(greaterThan((a), (b)))
#define R2D_TEX2D_PARAM(tex, samp) sampler2D tex
#define R2D_TEX2D_ARG(tex, samp) tex
#define R2D_SAMPLE(tex, samp, uv) textureLod((tex), (uv), 0.0)
#define R2D_TEX_SIZE(tex) max(textureSize((tex), 0), ivec2(1))
#define R2D_TEX_FETCH(tex, coord) texelFetch((tex), (coord), 0)

vec2 r2d_unpack_half2(uint bits) {
    return unpackHalf2x16(bits);
}

float r2d_uint_bits_to_float(uint bits) {
    return uintBitsToFloat(bits);
}
#endif

struct Render2dUniforms {
    float2 viewport_size_px;
    float scale_factor;
    float lut_height;
    float4 global_clip_px;
    float4 extra0;
    float4 extra1; // x = lut_width
};

struct PathPaintUniforms {
    float4 color0_linear;
    float4 color1_linear;
    float4 grad_params;
    uint4 kind_flags; // x = clip_chain_start, y = paint_mode, z = clip_chain_count, w = aux_bits
};

struct AnalyticInstance {
    float4 rect_px;        // x, y, w, h in physical pixels (for TexturedQuad: dest rect)
    float4 radii_px;       // tl, tr, br, bl (for TexturedQuad: uv_x, uv_y, uv_w, uv_h)
    float4 color0_linear;  // premultiplied linear RGBA
    float4 color1_linear;  // second stop or stroke premultiplied linear RGBA
    float4 grad_params;    // linear: (p0.xy, p1.xy) | radial: (c.xy, r0, r1) | border: (width, sigma, 0, 0)
    float4 clip_rect_px;   // x, y, w, h (w <= 0 disables per-instance rounded clip)
    float4 clip_radii_px;  // tl, tr, br, bl
    uint4 kind_flags;      // x=kind, y=paint_mode, z=flags|(chain_start<<8)|(chain_count<<24), w=aux_bits
};

struct PathVertex {
    float2 pos_px;
    float2 uv;
    float4 color_linear;
};

struct BlurParams {
    float2 texel_step;
    float sigma;
    int radius;
    float4 tint_linear;
};

// Constants matching Rust `AnalyticKind`
R2D_CONST uint KIND_SOLID_RECT = 0u;
R2D_CONST uint KIND_ROUNDED_RECT = 1u;
R2D_CONST uint KIND_ELLIPSE = 2u;
R2D_CONST uint KIND_RECT_SHADOW = 3u;
R2D_CONST uint KIND_TEXTURED_QUAD = 4u;

// Constants matching Rust `PaintMode`
R2D_CONST uint PAINT_SOLID = 0u;
R2D_CONST uint PAINT_LINEAR_GRAD2 = 1u;
R2D_CONST uint PAINT_RADIAL_GRAD2 = 2u;
R2D_CONST uint PAINT_LUT_LINEAR = 3u;
R2D_CONST uint PAINT_LUT_RADIAL = 4u;
R2D_CONST uint PAINT_SAMPLE_R8_COVERAGE = 5u;
R2D_CONST uint PAINT_SAMPLE_RGBA_PREMUL = 6u;
R2D_CONST uint PAINT_SAMPLE_RGBA_STRAIGHT = 7u;
R2D_CONST uint PAINT_SAMPLE_OPAQUE = 8u;

R2D_CONST uint FLAG_STROKE_BORDER    = 1u << 0;
R2D_CONST uint FLAG_FLIP_V           = 1u << 1;
R2D_CONST uint FLAG_SRGB_DECODE      = 1u << 2;
R2D_CONST uint FLAG_SRGB_ENCODE_UNDO = 1u << 3;

R2D_INLINE float3 decode_srgb_exact(float3 srgb) {
    float3 c = clamp(srgb, float3(0.0), float3(1.0));
    float3 lo = c / 12.92;
    float3 hi = pow((c + 0.055) / 1.055, float3(2.4));
    return r2d_select3_le(hi, lo, c, float3(0.04045));
}

R2D_INLINE float3 encode_srgb_exact(float3 lin) {
    float3 c = clamp(lin, float3(0.0), float3(1.0));
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(c, float3(1.0 / 2.4)) - 0.055;
    return r2d_select3_le(hi, lo, c, float3(0.0031308));
}

R2D_INLINE float3 apply_color_encoding_flags(float3 rgb, uint flags) {
    if ((flags & FLAG_SRGB_DECODE) != 0u) {
        return decode_srgb_exact(rgb);
    }
    if ((flags & FLAG_SRGB_ENCODE_UNDO) != 0u) {
        return encode_srgb_exact(rgb);
    }
    return rgb;
}

// Exact rounded-box SDF (Inigo Quilez), returning signed distance in physical pixels.
R2D_INLINE float sd_rounded_box(float2 p, float2 half_size, float4 radii) {
    float r = (p.x > 0.0) ? ((p.y > 0.0) ? radii.z : radii.y)
                          : ((p.y > 0.0) ? radii.w : radii.x);
    r = clamp(r, 0.0, min(half_size.x, half_size.y));
    float2 q = abs(p) - half_size + float2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, float2(0.0))) - r;
}

// Implicit ellipse distance approximation d = f(p) / |grad f(p)| with degenerate fallback (§5.1).
R2D_INLINE float sd_ellipse_approx(float2 p, float2 half_size) {
    float2 ab = max(half_size, float2(1e-4));
    float2 q = p / ab;
    float m2 = dot(q, q);
    if (m2 < 1e-8) {
        return -min(ab.x, ab.y);
    }
    float f = m2 - 1.0;
    float2 grad = 2.0 * (p / (ab * ab));
    float g_len = length(grad);
    if (g_len < 1e-6) {
        return length(p) - min(ab.x, ab.y);
    }
    return f / g_len;
}

// Abramowitz & Stegun fast erf approximation (max error < 1.5e-7) for analytic rect shadow (§5.4).
R2D_INLINE float fast_erf(float x) {
    float s = sign(x);
    float a = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * a);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                      - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
    return s * y;
}

R2D_INLINE float gaussian_box_shadow_coverage(float2 pos, float2 box_min, float2 box_max, float sigma) {
    float s = max(sigma, 0.5);
    float inv_s = 1.0 / (1.41421356 * s);
    float2 lo = (pos - box_min) * inv_s;
    float2 hi = (pos - box_max) * inv_s;
    float gx = 0.5 * (fast_erf(lo.x) - fast_erf(hi.x));
    float gy = 0.5 * (fast_erf(lo.y) - fast_erf(hi.y));
    return clamp(gx * gy, 0.0, 1.0);
}

R2D_INLINE float remap_two_stop_t(float t, uint aux_bits) {
    if (aux_bits == 0u) {
        return t;
    }
    float2 offs = r2d_unpack_half2(aux_bits);
    float o0 = offs.x;
    float o1 = offs.y;
    float span = o1 - o0;
    if (span > 1e-5) {
        return clamp((t - o0) / span, 0.0, 1.0);
    }
    return (t >= o0) ? 1.0 : 0.0;
}

R2D_INLINE float2 eval_px_to_ndc(float2 px, float2 viewport_size_px) {
    float2 ndc;
    ndc.x = (px.x / max(viewport_size_px.x, 1.0)) * 2.0 - 1.0;
    ndc.y = 1.0 - (px.y / max(viewport_size_px.y, 1.0)) * 2.0;
    return ndc;
}

R2D_INLINE void eval_analytic_vertex(
    uint vid,
    AnalyticInstance inst,
    float2 viewport_size_px,
    R2D_OUT(float2) out_ndc,
    R2D_OUT(float2) out_px_pos,
    R2D_OUT(float2) out_uv
) {
    const float2 corners[6] = {
        float2(0.0, 0.0),
        float2(1.0, 0.0),
        float2(1.0, 1.0),
        float2(0.0, 0.0),
        float2(1.0, 1.0),
        float2(0.0, 1.0)
    };
    uint kind = inst.kind_flags.x;
    float pad = (kind == KIND_TEXTURED_QUAD) ? 0.0 : 1.5;
    if (kind == KIND_RECT_SHADOW) {
        float sigma = max(inst.grad_params.y, 0.5);
        pad = ceil(sigma * 3.0) + 1.0;
    }

    float2 c = corners[vid];
    float2 origin = inst.rect_px.xy - float2(pad);
    float2 size = inst.rect_px.zw + float2(pad * 2.0);
    float2 px = origin + c * size;

    out_ndc = eval_px_to_ndc(px, viewport_size_px);
    out_px_pos = px;
    if (kind == KIND_TEXTURED_QUAD) {
        float u_coord = inst.radii_px.x + c.x * inst.radii_px.z;
        float v_t = ((inst.kind_flags.z & FLAG_FLIP_V) != 0u) ? (1.0 - c.y) : c.y;
        float v_coord = inst.radii_px.y + v_t * inst.radii_px.w;
        out_uv = float2(u_coord, v_coord);
    } else {
        out_uv = c;
    }
}

R2D_INLINE void eval_fullscreen_vertex(
    uint vid,
    R2D_OUT(float2) out_pos,
    R2D_OUT(float2) out_uv
) {
    const float2 pos[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    const float2 uv[3] = {
        float2(0.0,  1.0),
        float2(2.0,  1.0),
        float2(0.0, -1.0)
    };
    out_pos = pos[vid];
    out_uv = uv[vid];
}

#if defined(__METAL_VERSION__) || defined(R2D_FRAGMENT_STAGE)

R2D_INLINE float eval_rounded_clip_coverage(float2 px_pos, float4 clip_rect_px, float4 clip_radii_px) {
    float2 cc = clip_rect_px.xy + clip_rect_px.zw * 0.5;
    float2 ch = clip_rect_px.zw * 0.5;
    float cd = sd_rounded_box(px_pos - cc, ch, clip_radii_px);
    return clamp(0.5 - cd, 0.0, 1.0);
}

#define R2D_EVAL_CLIP_CHAIN(cov_var, px_pos_expr, clip_arr, start_expr, count_expr) \
    do { \
        uint _r2d_cs = (start_expr); \
        uint _r2d_cc = (count_expr); \
        for (uint _r2d_ci = 0u; _r2d_ci < _r2d_cc; ++_r2d_ci) { \
            uint _r2d_base = (_r2d_cs + _r2d_ci) * 2u; \
            (cov_var) *= eval_rounded_clip_coverage( \
                (px_pos_expr), \
                (clip_arr)[_r2d_base], \
                (clip_arr)[_r2d_base + 1u] \
            ); \
        } \
    } while (false)

R2D_INLINE float eval_analytic_shape_coverage(AnalyticInstance inst, float2 px_pos) {
    uint kind = inst.kind_flags.x;
    float coverage = 1.0;
    float2 center = inst.rect_px.xy + inst.rect_px.zw * 0.5;
    float2 half_size = inst.rect_px.zw * 0.5;
    float2 local = px_pos - center;

    if (kind == KIND_SOLID_RECT) {
        float d = sd_rounded_box(local, half_size, float4(0.0));
        coverage = clamp(0.5 - d, 0.0, 1.0);
    } else if (kind == KIND_ROUNDED_RECT) {
        float d = sd_rounded_box(local, half_size, inst.radii_px);
        coverage = clamp(0.5 - d, 0.0, 1.0);
        if ((inst.kind_flags.z & FLAG_STROKE_BORDER) != 0u) {
            float border_w = max(inst.grad_params.x, 0.5);
            float inner_d = d + border_w;
            float inner_cov = clamp(0.5 - inner_d, 0.0, 1.0);
            coverage = clamp(coverage - inner_cov, 0.0, 1.0);
        }
    } else if (kind == KIND_ELLIPSE) {
        float d = sd_ellipse_approx(local, half_size);
        coverage = clamp(0.5 - d, 0.0, 1.0);
        if ((inst.kind_flags.z & FLAG_STROKE_BORDER) != 0u) {
            float border_w = max(inst.grad_params.x, 0.5);
            float inner_cov = clamp(0.5 - (d + border_w), 0.0, 1.0);
            coverage = clamp(coverage - inner_cov, 0.0, 1.0);
        }
    } else if (kind == KIND_RECT_SHADOW) {
        float sigma = max(inst.grad_params.y, 0.5);
        float2 box_min = inst.rect_px.xy;
        float2 box_max = inst.rect_px.xy + inst.rect_px.zw;
        coverage = gaussian_box_shadow_coverage(px_pos, box_min, box_max, sigma);
        if (r2d_any_gt4(inst.radii_px, float4(0.0))) {
            float d = sd_rounded_box(local, half_size, inst.radii_px);
            float corner_fade = 0.5 * (1.0 - fast_erf(d / (1.41421356 * sigma)));
            coverage = min(coverage, clamp(corner_fade, 0.0, 1.0));
        }
    }

    if (inst.clip_rect_px.z > 0.0 && inst.clip_rect_px.w > 0.0) {
        coverage *= eval_rounded_clip_coverage(px_pos, inst.clip_rect_px, inst.clip_radii_px);
    }
    return coverage;
}

R2D_INLINE float4 eval_gradient_paint(
    uint mode,
    float4 color0_linear,
    float4 color1_linear,
    float4 grad_params,
    uint aux_bits,
    float2 px_pos,
    R2D_TEX2D_PARAM(grad_lut, samp),
    float lut_width,
    float lut_height
) {
    float lw = max(lut_width, 16.0);
    if (mode == PAINT_LINEAR_GRAD2 || mode == PAINT_LUT_LINEAR) {
        float2 a = grad_params.xy;
        float2 b = grad_params.zw;
        float2 ab = b - a;
        float denom = max(dot(ab, ab), 1e-6);
        float t = clamp(dot(px_pos - a, ab) / denom, 0.0, 1.0);
        if (mode == PAINT_LINEAR_GRAD2) {
            return mix(color0_linear, color1_linear, remap_two_stop_t(t, aux_bits));
        } else {
            float row = r2d_uint_bits_to_float(aux_bits);
            float u_lut = (0.5 + t * (lw - 1.0)) / lw;
            float v_lut = (row + 0.5) / max(lut_height, 1.0);
            return R2D_SAMPLE(grad_lut, samp, float2(u_lut, v_lut)) * color0_linear;
        }
    }
    if (mode == PAINT_RADIAL_GRAD2 || mode == PAINT_LUT_RADIAL) {
        float2 center = grad_params.xy;
        float r0 = grad_params.z;
        float r1 = max(grad_params.w, r0 + 1e-4);
        float d = length(px_pos - center);
        float t = clamp((d - r0) / (r1 - r0), 0.0, 1.0);
        if (mode == PAINT_RADIAL_GRAD2) {
            return mix(color0_linear, color1_linear, remap_two_stop_t(t, aux_bits));
        } else {
            float row = r2d_uint_bits_to_float(aux_bits);
            float u_lut = (0.5 + t * (lw - 1.0)) / lw;
            float v_lut = (row + 0.5) / max(lut_height, 1.0);
            return R2D_SAMPLE(grad_lut, samp, float2(u_lut, v_lut)) * color0_linear;
        }
    }
    return color0_linear;
}

R2D_INLINE float4 eval_paint_color(
    AnalyticInstance inst,
    float2 px_pos,
    float2 uv,
    R2D_TEX2D_PARAM(src_tex, src_samp),
    R2D_TEX2D_PARAM(grad_lut, lut_samp),
    float lut_width,
    float lut_height
) {
    uint mode = inst.kind_flags.y;
    uint flags = inst.kind_flags.z & 0xFFu;
    if (mode == PAINT_SOLID) {
        return inst.color0_linear;
    }
    if (mode >= PAINT_LINEAR_GRAD2 && mode <= PAINT_LUT_RADIAL) {
        return eval_gradient_paint(
            mode,
            inst.color0_linear,
            inst.color1_linear,
            inst.grad_params,
            inst.kind_flags.w,
            px_pos,
            R2D_TEX2D_ARG(grad_lut, lut_samp),
            lut_width,
            lut_height
        );
    }
    if (mode == PAINT_SAMPLE_R8_COVERAGE) {
        float cov = R2D_SAMPLE(src_tex, src_samp, uv).r;
        return inst.color0_linear * cov;
    }
    if (mode == PAINT_SAMPLE_RGBA_PREMUL) {
        float4 texel = R2D_SAMPLE(src_tex, src_samp, uv);
        texel.rgb = apply_color_encoding_flags(texel.rgb, flags);
        return texel * inst.color0_linear;
    }
    if (mode == PAINT_SAMPLE_RGBA_STRAIGHT) {
        // Exact per-texel premultiplication in linear light prior to bilinear interpolation:
        // prevents dark edge fringes when straight-alpha texels neighbor transparent [0,0,0,0] texels.
        int2 sz = R2D_TEX_SIZE(src_tex);
        float2 dims = float2(float(sz.x), float(sz.y));
        float2 coord = clamp(uv, float2(0.0), float2(1.0)) * dims - 0.5;
        int2 i0 = int2(floor(coord));
        float2 f = coord - float2(i0);
        int2 max_c = sz - int2(1);

        float4 t00 = R2D_TEX_FETCH(src_tex, clamp(i0,              int2(0), max_c));
        float4 t10 = R2D_TEX_FETCH(src_tex, clamp(i0 + int2(1, 0), int2(0), max_c));
        float4 t01 = R2D_TEX_FETCH(src_tex, clamp(i0 + int2(0, 1), int2(0), max_c));
        float4 t11 = R2D_TEX_FETCH(src_tex, clamp(i0 + int2(1, 1), int2(0), max_c));

        t00.rgb = apply_color_encoding_flags(t00.rgb, flags) * t00.a;
        t10.rgb = apply_color_encoding_flags(t10.rgb, flags) * t10.a;
        t01.rgb = apply_color_encoding_flags(t01.rgb, flags) * t01.a;
        t11.rgb = apply_color_encoding_flags(t11.rgb, flags) * t11.a;

        float4 premul = mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y);
        return premul * inst.color0_linear;
    }
    if (mode == PAINT_SAMPLE_OPAQUE) {
        float4 texel = R2D_SAMPLE(src_tex, src_samp, uv);
        float3 rgb = apply_color_encoding_flags(texel.rgb, flags);
        return float4(rgb, 1.0) * inst.color0_linear;
    }
    return inst.color0_linear;
}

R2D_INLINE float4 eval_gaussian_blur(
    float2 uv,
    BlurParams p,
    R2D_TEX2D_PARAM(src_tex, samp)
) {
    float sigma = max(p.sigma, 0.5);
    int r = clamp(p.radius, 1, 24);
    float inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma);

    float4 sum = R2D_SAMPLE(src_tex, samp, uv);
    float weight_sum = 1.0;

    for (int i = 1; i <= r; ++i) {
        float fi = float(i);
        float w = exp(-(fi * fi) * inv_two_sigma2);
        float2 off = p.texel_step * fi;
        sum += (R2D_SAMPLE(src_tex, samp, uv + off) + R2D_SAMPLE(src_tex, samp, uv - off)) * w;
        weight_sum += 2.0 * w;
    }
    return (sum / weight_sum) * p.tint_linear;
}

#endif // defined(__METAL_VERSION__) || defined(R2D_FRAGMENT_STAGE)

#endif // PRIMAT_RENDER2D_SHARED_H
