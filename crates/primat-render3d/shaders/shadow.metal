// PRI'MAT Engine — Metal 3.1 Shadow Map Pass Shaders (Reversed-Z Depth32Float, Single-Source Shared Math)

#include "compositional_shared.h"

struct ShadowOpaqueOut {
    float4 position [[position]];
};

vertex ShadowOpaqueOut vs_shadow_opaque(
    device const GpuBaseVertex*              base_verts  [[buffer(R3D_VB_BASE)]],
    device const GpuAuxVertex*               aux_verts   [[buffer(R3D_VB_AUX)]],
    constant PartUniforms&                   part        [[buffer(R3D_VB_PART)]],
    device const GpuComposableTissueMaterial* tissue_mats [[buffer(R3D_VB_TISSUE_MATERIALS)]],
    constant ShadowPassUniforms&             shadow_pass [[buffer(R3D_VB_SHADOW_PASS)]],
    uint                                     vid         [[vertex_id]]
) {
    GpuBaseVertex v = base_verts[vid];
    float3 world_pos = (part.world_mat * float4(v.pos_pad.xyz, 1.0f)).xyz;

    if (kSpecHasVertexDisplacement && part.material_index_flags.z != 0u) {
        GpuAuxVertex aux = aux_verts[vid];
        float disp_m = 0.0f;
        R3D_EVAL_TISSUE_VERTEX_DISPLACEMENT(
            tissue_mats[part.material_index_flags.x], aux.attr0, v.color0, v.uv1, disp_m
        );
        if (disp_m > 1e-6f) {
            float3 world_n = safe_norm3(
                (part.normal_mat * float4(v.normal_pad.xyz, 0.0f)).xyz,
                float3(0.0f, 1.0f, 0.0f)
            );
            world_pos += world_n * disp_m;
        }
    }

    ShadowOpaqueOut out;
    out.position = shadow_pass.light_view_proj * float4(world_pos, 1.0f);
    return out;
}

struct ShadowMaskedOut {
    float4 position [[position]];
    float4 color0;
    float2 uv0;
};

vertex ShadowMaskedOut vs_shadow_masked(
    device const GpuBaseVertex*  base_verts  [[buffer(R3D_VB_BASE)]],
    constant PartUniforms&       part        [[buffer(R3D_VB_PART)]],
    constant ShadowPassUniforms& shadow_pass [[buffer(R3D_VB_SHADOW_PASS)]],
    uint                         vid         [[vertex_id]]
) {
    GpuBaseVertex v = base_verts[vid];
    float3 world_pos = (part.world_mat * float4(v.pos_pad.xyz, 1.0f)).xyz;

    ShadowMaskedOut out;
    out.position = shadow_pass.light_view_proj * float4(world_pos, 1.0f);
    out.color0 = v.color0;
    out.uv0 = v.uv0;
    return out;
}

fragment void fs_shadow_masked_standard(
    ShadowMaskedOut                   in            [[stage_in]],
    constant PartUniforms&            part          [[buffer(R3D_FB_PART)]],
    device const GpuStandardMaterial* std_mats      [[buffer(R3D_FB_MATERIALS)]],
    texture2d<float>                  albedo_tex    [[texture(R3D_FT_ALBEDO_TEX)]],
    sampler                           linear_repeat [[sampler(R3D_FS_LINEAR_REPEAT)]]
) {
    GpuStandardMaterial mat = std_mats[part.material_index_flags.x];
    uint tex_flags = r3d_as_uint(mat.clearcoat_and_flags.w);
    float alpha = mat.base_color.a;
    if ((tex_flags & kStdTexFlagUseVertexColor) != 0u) {
        alpha *= in.color0.a;
    }
    if ((tex_flags & kStdTexFlagAlbedo) != 0u) {
        alpha *= albedo_tex.sample(linear_repeat, in.uv0).a;
    }
    float cutoff = mat.clearcoat_and_flags.z;
    if (cutoff > 0.001f && alpha < cutoff) {
        r3d_discard();
    }
}

fragment void fs_shadow_masked_unlit(
    ShadowMaskedOut                in            [[stage_in]],
    constant PartUniforms&         part          [[buffer(R3D_FB_PART)]],
    device const GpuUnlitMaterial* unlit_mats    [[buffer(R3D_FB_MATERIALS)]],
    texture2d<float>               albedo_tex    [[texture(R3D_FT_ALBEDO_TEX)]],
    sampler                        linear_repeat [[sampler(R3D_FS_LINEAR_REPEAT)]]
) {
    GpuUnlitMaterial mat = unlit_mats[part.material_index_flags.x];
    float alpha = mat.color.a;
    if (mat.params.y > 0.5f) {
        alpha *= in.color0.a;
    }
    if (mat.params.z > 0.5f) {
        alpha *= albedo_tex.sample(linear_repeat, in.uv0).a;
    }
    float cutoff = mat.params.w;
    if (cutoff > 0.001f && alpha < cutoff) {
        r3d_discard();
    }
}

// ============================================================================
// Cylindrical Fiber / Ribbon Shadow Pass
// ============================================================================

struct ShadowFiberOut {
    float4 position [[position]];
    float4 color0;
    float2 uv0;
    float2 uv1;
    float3 cov_diam;
};

vertex ShadowFiberOut vs_shadow_fiber(
    device const GpuBaseVertex*  base_verts  [[buffer(R3D_VB_BASE)]],
    device const GpuAuxVertex*   aux_verts   [[buffer(R3D_VB_AUX)]],
    constant PartUniforms&       part        [[buffer(R3D_VB_PART)]],
    constant ShadowPassUniforms& shadow_pass [[buffer(R3D_VB_SHADOW_PASS)]],
    uint                         vid         [[vertex_id]]
) {
    GpuBaseVertex v = base_verts[vid];
    float3 world_pos = (part.world_mat * float4(v.pos_pad.xyz, 1.0f)).xyz;
    float3 world_n = safe_norm3((part.normal_mat * float4(v.normal_pad.xyz, 0.0f)).xyz, float3(0.0f, 1.0f, 0.0f));

    int profile_id_v = int(floor(max(v.uv1.y, 0.0f) + 1e-4f));
    if (profile_id_v == 13 || profile_id_v == 12) {
        ShadowFiberOut culled;
        culled.position = float4(0.0f, 0.0f, -2.0f, 1.0f);
        culled.color0 = float4(0.0f);
        culled.uv0 = float2(0.0f);
        culled.uv1 = float2(0.0f);
        culled.cov_diam = float3(0.0f);
        return culled;
    }
    if (profile_id_v >= 10 && profile_id_v != 11) {
        float root_t = 1.0f - smoothstep(0.0f, 0.14f, clamp(v.uv0.y, 0.0f, 1.0f));
        float root_clear_m = (profile_id_v == 10) ? 0.00004f : 0.00014f;
        world_pos += world_n * (root_t * root_clear_m);
    }

    float4 tw = (part.material_index_flags.z != 0u) ? aux_verts[vid].attr0 : float4(0.0f, -1.0f, 0.0f, 0.0f);
    float3x3 world_rot = float3x3(part.world_mat[0].xyz, part.world_mat[1].xyz, part.world_mat[2].xyz);
    float3 T_w = safe_norm3(world_rot * tw.xyz, float3(0.0f, -1.0f, 0.0f));

    bool is_ortho = (shadow_pass.light_dir_or_pos_ortho.w > 0.5f);
    float3 obs = is_ortho
        ? safe_norm3(-shadow_pass.light_dir_or_pos_ortho.xyz, float3(0.0f, 1.0f, 0.0f))
        : shadow_pass.light_dir_or_pos_ortho.xyz;

    float inv_map_sz = (shadow_pass.params.w > 1e-6f) ? shadow_pass.params.w : (1.0f / 2048.0f);
    float proj_row0_len = max(
        length(float3(shadow_pass.light_view_proj[0].x, shadow_pass.light_view_proj[1].x, shadow_pass.light_view_proj[2].x)),
        0.10f
    );
    float texel_scale = (2.0f / proj_row0_len) * inv_map_sz;

    FiberVertexExpansion exp_res = eval_cylindrical_fiber_expansion(
        world_pos,
        T_w,
        tw.w,
        v.uv1,
        obs,
        is_ortho,
        texel_scale,
        1.18f,
        world_n,
        false
    );

    ShadowFiberOut out;
    out.position = shadow_pass.light_view_proj * float4(exp_res.world_pos, 1.0f);
    out.color0 = v.color0;
    out.uv0 = v.uv0;
    out.uv1 = v.uv1;
    out.cov_diam = float3(exp_res.subpixel_coverage, exp_res.optical_diameter_px, exp_res.raster_diameter_px);
    return out;
}

fragment void fs_shadow_fiber(
    ShadowFiberOut                 in          [[stage_in]],
    constant PartUniforms&         part        [[buffer(R3D_FB_PART)]],
    device const GpuFiberMaterial* fiber_mats  [[buffer(R3D_FB_MATERIALS)]],
    constant ShadowPassUniforms&   shadow_pass [[buffer(R3D_VB_SHADOW_PASS)]]
) {
    GpuFiberMaterial mat = fiber_mats[part.material_index_flags.x];
    float stylize = clamp(mat.hair_params.w, 0.0f, 1.0f);
    float u_across = clamp(in.uv0.x, 0.0f, 1.0f);
    float v_along = clamp(in.uv0.y, 0.0f, 1.0f);
    float raw_tag = max(in.uv1.y, 0.0f);
    int profile_id = int(floor(raw_tag + 1e-4f));

    if (profile_id == 13 || profile_id == 12) {
        r3d_discard();
    }

    if (profile_id >= 10) {
        float cov = eval_cylindrical_fiber_coverage(
            u_across,
            v_along,
            in.cov_diam.x,
            in.cov_diam.y,
            profile_id,
            stylize,
            in.cov_diam.z
        );
        float mean_T = clamp(dot(in.color0.rgb, float3(0.3333f)), 0.0f, 1.0f);
        float strand_opacity = clamp(cov * (1.0f - 0.68f * mean_T) * 1.15f, 0.0f, 1.0f);
        float ign = fract(52.9829189f * fract(dot(floor(in.position.xy), float2(0.06711056f, 0.00583715f))));
        if (strand_opacity < mix(0.14f, 0.92f, ign)) {
            r3d_discard();
        }
        return;
    }

    float cutoff = (shadow_pass.params.x > 0.001f) ? shadow_pass.params.x : max(mat.coverage_params.x, 0.28f);
    float edge_envelope = sin(u_across * kPi);
    float tip_fade = 1.0f - smoothstep(0.66f, 1.0f, v_along) * mix(0.82f, 0.35f, stylize);
    float coverage = clamp(edge_envelope * tip_fade * 1.38f, 0.0f, 1.0f);
    if (coverage < cutoff) {
        r3d_discard();
    }
}
