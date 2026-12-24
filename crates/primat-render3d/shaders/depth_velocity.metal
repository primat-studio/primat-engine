// PRI'MAT Engine — Metal 3.1 Auxiliary Depth, World-Normal/Roughness & Velocity Prepass (Single-Source Shared Math)

#include "compositional_shared.h"

struct DepthVelocityVSOut {
    float4 position        [[position]];
    float4 curr_clip_unjit;
    float4 prev_clip_unjit;
    float3 world_normal;
    float2 uv0;
    float2 uv1;
    float2 aux_params;
};

struct DepthVelocityFSOut {
    float4 normal_roughness [[color(0)]];
    float2 velocity         [[color(1)]];
};

vertex DepthVelocityVSOut vs_depth_velocity(
    device const GpuBaseVertex*              base_verts      [[buffer(R3D_VB_BASE)]],
    device const GpuAuxVertex*               aux_verts       [[buffer(R3D_VB_AUX)]],
    constant FrameUniforms&                  frame           [[buffer(R3D_VB_FRAME)]],
    constant PartUniforms&                   part            [[buffer(R3D_VB_PART)]],
    device const GpuComposableTissueMaterial* tissue_mats    [[buffer(R3D_VB_TISSUE_MATERIALS)]],
    device const GpuBaseVertex*              prev_base_verts [[buffer(R3D_VB_PREV_BASE)]],
    uint                                     vid             [[vertex_id]]
) {
    GpuBaseVertex v = base_verts[vid];
    GpuBaseVertex pv = prev_base_verts[vid];
    float3 world_pos = (part.world_mat * float4(v.pos_pad.xyz, 1.0f)).xyz;
    float3 prev_world_pos = (part.prev_world_mat * float4(pv.pos_pad.xyz, 1.0f)).xyz;
    float3 world_n = safe_norm3((part.normal_mat * float4(v.normal_pad.xyz, 0.0f)).xyz, float3(0.0f, 1.0f, 0.0f));

    uint mat_class = part.material_index_flags.y;
    float roughness_hint = 0.45f;
    if (mat_class == kMatClassRefractiveChamber) {
        roughness_hint = 0.10f;
    } else if (mat_class == kMatClassMineralizedWet) {
        roughness_hint = 0.14f;
    } else if (mat_class == kMatClassWetSurface) {
        roughness_hint = 0.16f;
    } else if (mat_class == kMatClassStandard) {
        roughness_hint = 0.35f;
    } else if (mat_class == kMatClassUnlit) {
        roughness_hint = 1.0f;
    } else if (mat_class == kMatClassComposableTissue) {
        uint tidx = part.material_index_flags.x;
        float sebum = tissue_mats[tidx].macules_and_coat.z;
        roughness_hint = mix(0.54f, 0.36f, clamp(sebum * v.color0.a, 0.0f, 1.0f));
        if (kSpecHasVertexDisplacement && part.material_index_flags.z != 0u) {
            GpuAuxVertex aux = aux_verts[vid];
            float disp_m = 0.0f;
            R3D_EVAL_TISSUE_VERTEX_DISPLACEMENT(tissue_mats[tidx], aux.attr0, v.color0, v.uv1, disp_m);
            if (disp_m > 1e-6f) {
                world_pos += world_n * disp_m;
                float3 prev_n = safe_norm3((part.prev_world_mat * float4(pv.normal_pad.xyz, 0.0f)).xyz, world_n);
                prev_world_pos += prev_n * disp_m;
            }
        }
    }

    DepthVelocityVSOut out;
    out.position = frame.view_proj * float4(world_pos, 1.0f);
    out.curr_clip_unjit = frame.unjittered_view_proj * float4(world_pos, 1.0f);
    out.prev_clip_unjit = frame.prev_view_proj * float4(prev_world_pos, 1.0f);
    out.world_normal = world_n;
    out.uv0 = v.uv0;
    out.uv1 = v.uv1;
    out.aux_params = float2(roughness_hint, 0.0f);
    return out;
}

fragment DepthVelocityFSOut fs_depth_velocity(
    DepthVelocityVSOut                in            [[stage_in]],
    constant PartUniforms&            part          [[buffer(R3D_FB_PART)]],
    device const GpuStandardMaterial* std_mats      [[buffer(R3D_FB_MATERIALS)]],
    bool                              is_front_face [[front_facing]]
) {
    float3 N = safe_norm3(in.world_normal, float3(0.0f, 1.0f, 0.0f));
    if (!is_front_face) {
        N = -N;
    }

    float roughness = in.aux_params.x;
    if (part.material_index_flags.y == kMatClassStandard) {
        roughness = clamp(std_mats[part.material_index_flags.x].surface_params.x, 0.04f, 1.0f);
    }

    float2 curr_ndc = in.curr_clip_unjit.xy / max(abs(in.curr_clip_unjit.w), 1e-6f) * (in.curr_clip_unjit.w < 0.0f ? -1.0f : 1.0f);
    float2 prev_ndc = in.prev_clip_unjit.xy / max(abs(in.prev_clip_unjit.w), 1e-6f) * (in.prev_clip_unjit.w < 0.0f ? -1.0f : 1.0f);
    float2 curr_uv = ndc_to_uv(curr_ndc);
    float2 prev_uv = ndc_to_uv(prev_ndc);

    DepthVelocityFSOut out;
    out.normal_roughness = float4(N * 0.5f + 0.5f, clamp(roughness, 0.04f, 1.0f));
    out.velocity = curr_uv - prev_uv;
    return out;
}

// ============================================================================
// Alpha-Masked Standard / Unlit Depth-Velocity Prepass (Separate Typed Entry Points)
// ============================================================================

struct DepthVelocityMaskedVSOut {
    float4 position        [[position]];
    float4 curr_clip_unjit;
    float4 prev_clip_unjit;
    float3 world_normal;
    float4 color0;
    float2 uv0;
    float  roughness_hint;
};

vertex DepthVelocityMaskedVSOut vs_depth_velocity_masked(
    device const GpuBaseVertex* base_verts      [[buffer(R3D_VB_BASE)]],
    constant FrameUniforms&     frame           [[buffer(R3D_VB_FRAME)]],
    constant PartUniforms&      part            [[buffer(R3D_VB_PART)]],
    device const GpuBaseVertex* prev_base_verts [[buffer(R3D_VB_PREV_BASE)]],
    uint                        vid             [[vertex_id]]
) {
    GpuBaseVertex v = base_verts[vid];
    GpuBaseVertex pv = prev_base_verts[vid];
    float3 world_pos = (part.world_mat * float4(v.pos_pad.xyz, 1.0f)).xyz;
    float3 prev_world_pos = (part.prev_world_mat * float4(pv.pos_pad.xyz, 1.0f)).xyz;
    float3 world_n = safe_norm3((part.normal_mat * float4(v.normal_pad.xyz, 0.0f)).xyz, float3(0.0f, 1.0f, 0.0f));

    uint mat_class = part.material_index_flags.y;
    float roughness_hint = (mat_class == kMatClassUnlit) ? 1.0f : 0.35f;

    DepthVelocityMaskedVSOut out;
    out.position = frame.view_proj * float4(world_pos, 1.0f);
    out.curr_clip_unjit = frame.unjittered_view_proj * float4(world_pos, 1.0f);
    out.prev_clip_unjit = frame.prev_view_proj * float4(prev_world_pos, 1.0f);
    out.world_normal = world_n;
    out.color0 = v.color0;
    out.uv0 = v.uv0;
    out.roughness_hint = roughness_hint;
    return out;
}

fragment DepthVelocityFSOut fs_depth_velocity_masked_standard(
    DepthVelocityMaskedVSOut          in            [[stage_in]],
    constant PartUniforms&            part          [[buffer(R3D_FB_PART)]],
    device const GpuStandardMaterial* std_mats      [[buffer(R3D_FB_MATERIALS)]],
    texture2d<float>                  albedo_tex    [[texture(R3D_FT_ALBEDO_TEX)]],
    sampler                           linear_repeat [[sampler(R3D_FS_LINEAR_REPEAT)]],
    bool                              is_front_face [[front_facing]]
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

    float3 N = safe_norm3(in.world_normal, float3(0.0f, 1.0f, 0.0f));
    if (!is_front_face) {
        N = -N;
    }
    float roughness = clamp(mat.surface_params.x, 0.04f, 1.0f);

    float2 curr_ndc = in.curr_clip_unjit.xy / max(abs(in.curr_clip_unjit.w), 1e-6f) * (in.curr_clip_unjit.w < 0.0f ? -1.0f : 1.0f);
    float2 prev_ndc = in.prev_clip_unjit.xy / max(abs(in.prev_clip_unjit.w), 1e-6f) * (in.prev_clip_unjit.w < 0.0f ? -1.0f : 1.0f);

    DepthVelocityFSOut out;
    out.normal_roughness = float4(N * 0.5f + 0.5f, roughness);
    out.velocity = ndc_to_uv(curr_ndc) - ndc_to_uv(prev_ndc);
    return out;
}

fragment DepthVelocityFSOut fs_depth_velocity_masked_unlit(
    DepthVelocityMaskedVSOut       in            [[stage_in]],
    constant PartUniforms&         part          [[buffer(R3D_FB_PART)]],
    device const GpuUnlitMaterial* unlit_mats    [[buffer(R3D_FB_MATERIALS)]],
    texture2d<float>               albedo_tex    [[texture(R3D_FT_ALBEDO_TEX)]],
    sampler                        linear_repeat [[sampler(R3D_FS_LINEAR_REPEAT)]],
    bool                           is_front_face [[front_facing]]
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

    float3 N = safe_norm3(in.world_normal, float3(0.0f, 1.0f, 0.0f));
    if (!is_front_face) {
        N = -N;
    }

    float2 curr_ndc = in.curr_clip_unjit.xy / max(abs(in.curr_clip_unjit.w), 1e-6f) * (in.curr_clip_unjit.w < 0.0f ? -1.0f : 1.0f);
    float2 prev_ndc = in.prev_clip_unjit.xy / max(abs(in.prev_clip_unjit.w), 1e-6f) * (in.prev_clip_unjit.w < 0.0f ? -1.0f : 1.0f);

    DepthVelocityFSOut out;
    out.normal_roughness = float4(N * 0.5f + 0.5f, 1.0f);
    out.velocity = ndc_to_uv(curr_ndc) - ndc_to_uv(prev_ndc);
    return out;
}

// ============================================================================
// Solid-Core Cylindrical Fiber Prepass
// ============================================================================

vertex DepthVelocityVSOut vs_depth_velocity_fiber(
    device const GpuBaseVertex* base_verts      [[buffer(R3D_VB_BASE)]],
    device const GpuAuxVertex*  aux_verts       [[buffer(R3D_VB_AUX)]],
    constant FrameUniforms&     frame           [[buffer(R3D_VB_FRAME)]],
    constant PartUniforms&      part            [[buffer(R3D_VB_PART)]],
    device const GpuBaseVertex* prev_base_verts [[buffer(R3D_VB_PREV_BASE)]],
    uint                        vid             [[vertex_id]]
) {
    GpuBaseVertex v = base_verts[vid];
    GpuBaseVertex pv = prev_base_verts[vid];
    float3 center_w = (part.world_mat * float4(v.pos_pad.xyz, 1.0f)).xyz;
    float3 prev_center_w = (part.prev_world_mat * float4(pv.pos_pad.xyz, 1.0f)).xyz;
    float3 world_n = safe_norm3((part.normal_mat * float4(v.normal_pad.xyz, 0.0f)).xyz, float3(0.0f, 1.0f, 0.0f));
    float3 prev_n = safe_norm3((part.prev_world_mat * float4(pv.normal_pad.xyz, 0.0f)).xyz, world_n);

    int profile_id_v = int(floor(max(v.uv1.y, 0.0f) + 1e-4f));
    if (profile_id_v >= 10) {
        float root_t = 1.0f - smoothstep(0.0f, 0.14f, clamp(v.uv0.y, 0.0f, 1.0f));
        float root_clear_m = (profile_id_v == 12) ? 0.00042f : ((profile_id_v == 11) ? 0.00028f : 0.00018f);
        center_w += world_n * (root_t * root_clear_m);
        prev_center_w += prev_n * (root_t * root_clear_m);
    }

    float4 tw = (part.material_index_flags.z != 0u) ? aux_verts[vid].attr0 : float4(0.0f, -1.0f, 0.0f, 0.0f);
    float3x3 world_rot = float3x3(part.world_mat[0].xyz, part.world_mat[1].xyz, part.world_mat[2].xyz);
    float3 T_w = safe_norm3(world_rot * tw.xyz, float3(0.0f, -1.0f, 0.0f));

    bool is_ortho = is_ortho_projection(frame);
    float3 cam_pos_or_fwd = is_ortho
        ? safe_norm3(float3(frame.view_mat[0][2], frame.view_mat[1][2], frame.view_mat[2][2]), float3(0.0f, 0.0f, 1.0f))
        : frame.camera_pos_fov.xyz;
    float px_world_scale = is_ortho
        ? ((2.0f / max(abs(frame.proj_mat[1][1]), 1e-5f)) * frame.viewport_size_inv.w)
        : (2.0f * tan(frame.camera_pos_fov.w * 0.5f) * frame.viewport_size_inv.w);
    FiberVertexExpansion exp_res = eval_cylindrical_fiber_expansion(
        center_w,
        T_w,
        tw.w,
        v.uv1,
        cam_pos_or_fwd,
        is_ortho,
        px_world_scale,
        1.65f,
        world_n,
        false
    );
    bool collapse_to_axis = (profile_id_v == 13) || (profile_id_v >= 10 && exp_res.optical_diameter_px < 0.90f);
    float3 delta_exp = collapse_to_axis ? float3(0.0f) : (exp_res.world_pos - center_w);
    float3 world_pos = center_w + delta_exp;
    float3 prev_world_pos = prev_center_w + delta_exp;

    DepthVelocityVSOut out;
    out.position = frame.view_proj * float4(world_pos, 1.0f);
    out.curr_clip_unjit = frame.unjittered_view_proj * float4(world_pos, 1.0f);
    out.prev_clip_unjit = frame.prev_view_proj * float4(prev_world_pos, 1.0f);
    out.world_normal = world_n;
    out.uv0 = v.uv0;
    out.uv1 = float2(exp_res.subpixel_coverage, v.uv1.y);
    out.aux_params = float2(exp_res.optical_diameter_px, exp_res.raster_diameter_px);
    return out;
}

fragment DepthVelocityFSOut fs_depth_velocity_fiber(
    DepthVelocityVSOut             in            [[stage_in]],
    constant FrameUniforms&        frame         [[buffer(R3D_FB_FRAME)]],
    constant PartUniforms&         part          [[buffer(R3D_FB_PART)]],
    device const GpuFiberMaterial* fiber_mats    [[buffer(R3D_FB_MATERIALS)]],
    bool                           is_front_face [[front_facing]]
) {
    (void)frame;
    GpuFiberMaterial mat = fiber_mats[part.material_index_flags.x];
    float stylize = clamp(mat.hair_params.w, 0.0f, 1.0f);
    float cutoff = max(mat.coverage_params.x, 0.28f);

    float u_across = clamp(in.uv0.x, 0.0f, 1.0f);
    float v_along = clamp(in.uv0.y, 0.0f, 1.0f);
    float raw_tag = max(in.uv1.y, 0.0f);
    int profile_id = int(floor(raw_tag + 1e-4f));

    if (profile_id == 13) {
        r3d_discard();
    }

    float coverage = 1.0f;
    float req_core = cutoff;
    if (profile_id >= 10) {
        coverage = eval_cylindrical_fiber_coverage(
            u_across,
            v_along,
            in.uv1.x,
            in.aux_params.x,
            profile_id,
            stylize,
            in.aux_params.y
        );
        req_core = 0.96f;
    } else {
        float edge_envelope = sin(u_across * kPi);
        float tip_fade = 1.0f - smoothstep(0.66f, 1.0f, v_along) * mix(0.82f, 0.35f, stylize);
        coverage = clamp(edge_envelope * tip_fade * 1.38f, 0.0f, 1.0f);
        req_core = max(cutoff, 0.96f);
    }

    if (coverage < req_core) {
        r3d_discard();
    }

    float3 N = safe_norm3(in.world_normal, float3(0.0f, 1.0f, 0.0f));
    if (!is_front_face) {
        N = -N;
    }

    float2 curr_ndc = in.curr_clip_unjit.xy / max(abs(in.curr_clip_unjit.w), 1e-6f) * (in.curr_clip_unjit.w < 0.0f ? -1.0f : 1.0f);
    float2 prev_ndc = in.prev_clip_unjit.xy / max(abs(in.prev_clip_unjit.w), 1e-6f) * (in.prev_clip_unjit.w < 0.0f ? -1.0f : 1.0f);

    DepthVelocityFSOut out;
    out.normal_roughness = float4(N * 0.5f + 0.5f, mix(0.32f, 0.48f, stylize));
    out.velocity = ndc_to_uv(curr_ndc) - ndc_to_uv(prev_ndc);
    return out;
}
