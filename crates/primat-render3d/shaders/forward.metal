// PRI'MAT Engine — Metal 3.1 Forward PBR + Compositional Biophysical Shaders (All 9 Material Classes)
// Built on single-source shared headers with compile-time function constant specialization (`0..=13`).

#include "compositional_shared.h"

struct ForwardVSOut {
    float4 position [[position]];
    float3 world_pos;
    float3 world_normal;
    float3 world_tangent;
    float3 world_bitangent;
    float4 color0;
    float2 uv0;
    float2 uv1;
    float4 aux0;
    float4 aux1;
};

namespace {

inline uint get_active_light_count(constant FrameUniforms& frame, constant PartUniforms& part) {
    return (part.light_slice_and_ids.y > 0u)
        ? part.light_slice_and_ids.y
        : frame.light_count_shadow_count_debug_mode_flags.x;
}

inline uint get_active_light_index(
    constant PartUniforms& part,
    device const uint*     light_indices,
    uint                   slot
) {
    return (part.light_slice_and_ids.y > 0u)
        ? light_indices[part.light_slice_and_ids.x + slot]
        : slot;
}

inline float3x3 reconstruct_tbn(ForwardVSOut in, bool is_front_face) {
    return reconstruct_tbn_vectors(in.world_normal, in.world_tangent, in.world_bitangent, is_front_face);
}

inline float eval_shadow_vis_msl(
    constant FrameUniforms&        frame,
    device const GpuShadowCascade* cascades,
    depth2d_array<float>           shadow_maps,
    sampler                        linear_clamp,
    sampler                        shadow_cmp,
    int                            shadow_idx,
    float3                         world_pos,
    float3                         geo_normal,
    float3                         L,
    float                          penumbra_scale,
    float2                         frag_xy
) {
    uint cascade_count = frame.light_count_shadow_count_debug_mode_flags.y;
    if (shadow_idx < 0 || uint(shadow_idx) >= cascade_count) {
        return 1.0f;
    }
    return evaluate_shadow_cascade_visibility(
        cascades[uint(shadow_idx)], shadow_maps, linear_clamp, shadow_cmp,
        uint(shadow_idx), world_pos, geo_normal, L, penumbra_scale, frag_xy, frame.env_params.w
    );
}

inline float eval_fiber_shadow_vis_msl(
    constant FrameUniforms&        frame,
    device const GpuShadowCascade* cascades,
    depth2d_array<float>           shadow_maps,
    sampler                        shadow_cmp,
    int                            shadow_idx,
    float3                         world_pos,
    float3                         macro_normal,
    float3                         L,
    float2                         frag_xy
) {
    uint cascade_count = frame.light_count_shadow_count_debug_mode_flags.y;
    if (shadow_idx < 0 || uint(shadow_idx) >= cascade_count) {
        return 1.0f;
    }
    return evaluate_fiber_cascade_shadow_visibility(
        cascades[uint(shadow_idx)], shadow_maps, shadow_cmp,
        uint(shadow_idx), world_pos, macro_normal, L, frag_xy, frame.env_params.w
    );
}

} // namespace

// ============================================================================
// Vertex Shaders
// ============================================================================

vertex ForwardVSOut vs_forward_main(
    device const GpuBaseVertex*              base_verts  [[buffer(R3D_VB_BASE)]],
    device const GpuAuxVertex*               aux_verts   [[buffer(R3D_VB_AUX)]],
    constant FrameUniforms&                  frame       [[buffer(R3D_VB_FRAME)]],
    constant PartUniforms&                   part        [[buffer(R3D_VB_PART)]],
    device const GpuComposableTissueMaterial* tissue_mats [[buffer(R3D_VB_TISSUE_MATERIALS)]],
    uint                                     vid         [[vertex_id]]
) {
    GpuBaseVertex v = base_verts[vid];
    float3 world_pos = (part.world_mat * float4(v.pos_pad.xyz, 1.0f)).xyz;
    float3 world_n = safe_norm3((part.normal_mat * float4(v.normal_pad.xyz, 0.0f)).xyz, float3(0.0f, 1.0f, 0.0f));

    float4 aux0 = float4(0.0f);
    float4 aux1 = float4(0.0f);
    if (part.material_index_flags.z != 0u) {
        GpuAuxVertex a = aux_verts[vid];
        aux0 = a.attr0;
        aux1 = a.attr1;
        if (kSpecHasVertexDisplacement) {
            float disp_m = 0.0f;
            R3D_EVAL_TISSUE_VERTEX_DISPLACEMENT(
                tissue_mats[part.material_index_flags.x], aux0, v.color0, v.uv1, disp_m
            );
            if (disp_m > 1e-6f) {
                world_pos += world_n * disp_m;
            }
        }
    }

    float3x3 world_lin = float3x3(part.world_mat[0].xyz, part.world_mat[1].xyz, part.world_mat[2].xyz);
    float3 raw_t = world_lin * v.tangent_w.xyz;
    float3 ortho_t = raw_t - world_n * dot(world_n, raw_t);
    float3 world_t;
    float3 world_b;
    if (dot(ortho_t, ortho_t) > 1e-10f) {
        world_t = normalize(ortho_t);
        float hand = (v.tangent_w.w < 0.0f) ? -1.0f : 1.0f;
        if ((part.light_slice_and_ids.w & kPartFlagMirroredWinding) != 0u) {
            hand = -hand;
        }
        world_b = cross(world_n, world_t) * hand;
    } else {
        build_orthonormal_basis(world_n, world_t, world_b);
    }

    ForwardVSOut out;
    out.position = frame.view_proj * float4(world_pos, 1.0f);
    out.world_pos = world_pos;
    out.world_normal = world_n;
    out.world_tangent = world_t;
    out.world_bitangent = world_b;
    out.color0 = v.color0;
    out.uv0 = v.uv0;
    out.uv1 = v.uv1;
    out.aux0 = aux0;
    out.aux1 = aux1;
    return out;
}

inline ForwardVSOut eval_vs_forward_fiber(
    device const GpuBaseVertex* base_verts,
    device const GpuAuxVertex*  aux_verts,
    constant FrameUniforms&     frame,
    constant PartUniforms&      part,
    uint                        vid,
    bool                        collapse_subpixel_core
) {
    GpuBaseVertex v = base_verts[vid];
    float3 center_w = (part.world_mat * float4(v.pos_pad.xyz, 1.0f)).xyz;
    float3 world_n = safe_norm3((part.normal_mat * float4(v.normal_pad.xyz, 0.0f)).xyz, float3(0.0f, 1.0f, 0.0f));

    int profile_id_v = int(floor(max(v.uv1.y, 0.0f) + 1e-4f));
    if (profile_id_v >= 10 && profile_id_v != 11) {
        float root_t = 1.0f - smoothstep(0.0f, 0.14f, clamp(v.uv0.y, 0.0f, 1.0f));
        float root_clear_m = (profile_id_v == 12) ? 0.00036f : ((profile_id_v == 10) ? 0.00004f : 0.00014f);
        center_w += world_n * (root_t * root_clear_m);
    }

    float4 tw = (part.material_index_flags.z != 0u) ? aux_verts[vid].attr0 : float4(0.0f, -1.0f, 0.0f, 0.0f);
    float3x3 world_lin = float3x3(part.world_mat[0].xyz, part.world_mat[1].xyz, part.world_mat[2].xyz);
    float3 T_w = safe_norm3(world_lin * tw.xyz, float3(0.0f, -1.0f, 0.0f));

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
    bool collapse_axis = false;
    if (collapse_subpixel_core) {
        uint dbg = frame.light_count_shadow_count_debug_mode_flags.z;
        bool is_opaque_dbg = (dbg == kDebugViewFiberGeometry)
            || (dbg == kDebugViewFiberCoverage)
            || (dbg == kDebugViewFiberStrandId);
        if (!is_opaque_dbg && (exp_res.profile_id == 13 || (exp_res.profile_id >= 10 && exp_res.optical_diameter_px < 0.90f))) {
            collapse_axis = true;
        }
    }
    float3 world_pos = collapse_axis ? center_w : exp_res.world_pos;

    float3 ortho_t = T_w - world_n * dot(world_n, T_w);
    float3 world_t;
    float3 world_b;
    if (dot(ortho_t, ortho_t) > 1e-10f) {
        world_t = normalize(ortho_t);
        world_b = cross(world_n, world_t);
    } else {
        build_orthonormal_basis(world_n, world_t, world_b);
    }

    ForwardVSOut out;
    out.position = frame.view_proj * float4(world_pos, 1.0f);
    out.world_pos = world_pos;
    out.world_normal = world_n;
    out.world_tangent = world_t;
    out.world_bitangent = exp_res.side_vec;
    out.color0 = v.color0;
    out.uv0 = v.uv0;
    out.uv1 = v.uv1;
    out.aux0 = float4(T_w, exp_res.subpixel_coverage);
    out.aux1 = float4(exp_res.optical_diameter_px, exp_res.raster_diameter_px, exp_res.strand_seed, tw.w);
    return out;
}

vertex ForwardVSOut vs_forward_fiber(
    device const GpuBaseVertex* base_verts [[buffer(R3D_VB_BASE)]],
    device const GpuAuxVertex*  aux_verts  [[buffer(R3D_VB_AUX)]],
    constant FrameUniforms&     frame      [[buffer(R3D_VB_FRAME)]],
    constant PartUniforms&      part       [[buffer(R3D_VB_PART)]],
    uint                        vid        [[vertex_id]]
) {
    return eval_vs_forward_fiber(base_verts, aux_verts, frame, part, vid, false);
}

vertex ForwardVSOut vs_forward_fiber_core(
    device const GpuBaseVertex* base_verts [[buffer(R3D_VB_BASE)]],
    device const GpuAuxVertex*  aux_verts  [[buffer(R3D_VB_AUX)]],
    constant FrameUniforms&     frame      [[buffer(R3D_VB_FRAME)]],
    constant PartUniforms&      part       [[buffer(R3D_VB_PART)]],
    uint                        vid        [[vertex_id]]
) {
    return eval_vs_forward_fiber(base_verts, aux_verts, frame, part, vid, true);
}

// ============================================================================
// Class 0: Standard Metallic-Roughness PBR Fragment Shader
// ============================================================================

fragment float4 fs_forward_standard(
    ForwardVSOut                      in            [[stage_in]],
    constant FrameUniforms&           frame         [[buffer(R3D_FB_FRAME)]],
    constant PartUniforms&            part          [[buffer(R3D_FB_PART)]],
    device const GpuLight*            lights        [[buffer(R3D_FB_LIGHTS)]],
    device const GpuShadowCascade*    cascades      [[buffer(R3D_FB_SHADOWS)]],
    device const GpuStandardMaterial* materials     [[buffer(R3D_FB_MATERIALS)]],
    device const uint*                light_indices [[buffer(R3D_FB_LIGHT_INDICES)]],
    texturecube<float>                ibl_cube      [[texture(R3D_FT_IBL_CUBE)]],
    texture2d<float>                  dfg_lut       [[texture(R3D_FT_DFG_LUT)]],
    depth2d_array<float>              shadow_maps   [[texture(R3D_FT_SHADOW_MAPS)]],
    texture2d<float>                  screen_ao_tex [[texture(R3D_FT_SCREEN_AO)]],
    texture2d<float>                  albedo_tex    [[texture(R3D_FT_ALBEDO_TEX)]],
    texture2d<float>                  normal_tex    [[texture(R3D_FT_NORMAL_TEX)]],
    texture2d<float>                  orm_tex       [[texture(R3D_FT_ORM_TEX)]],
    texture2d<float>                  emissive_tex  [[texture(R3D_FT_EMISSIVE_TEX)]],
    sampler                           linear_clamp  [[sampler(R3D_FS_LINEAR_CLAMP)]],
    sampler                           linear_repeat [[sampler(R3D_FS_LINEAR_REPEAT)]],
    sampler                           shadow_cmp    [[sampler(R3D_FS_SHADOW_CMP)]],
    bool                              is_front_face [[front_facing]]
) {
    GpuStandardMaterial mat = materials[part.material_index_flags.x];
    uint tex_flags = r3d_as_uint(mat.clearcoat_and_flags.w);
    uint frame_flags = frame.light_count_shadow_count_debug_mode_flags.w;
    uint part_flags = part.light_slice_and_ids.w;

    float4 base_col = mat.base_color;
    if ((tex_flags & kStdTexFlagUseVertexColor) != 0u) {
        base_col *= in.color0;
    }
    if (kSpecHasAlbedoTex && (tex_flags & kStdTexFlagAlbedo) != 0u) {
        base_col *= albedo_tex.sample(linear_repeat, in.uv0);
    }

    float a2c_coverage = 1.0f;
    if (kSpecAlphaMasked) {
        float alpha_cutoff = mat.clearcoat_and_flags.z;
        bool use_a2c = ((part_flags & kPartFlagAlphaToCoverage) != 0u) && ((frame_flags & kFrameFlagMSAAActive) != 0u);
        if (alpha_cutoff > 0.001f) {
            if (use_a2c) {
                a2c_coverage = clamp((base_col.a - alpha_cutoff) / max(r3d_fwidth(base_col.a), 1e-4f) + 0.5f, 0.0f, 1.0f);
                if (a2c_coverage <= 1e-3f) {
                    r3d_discard();
                }
            } else if (base_col.a < alpha_cutoff) {
                r3d_discard();
            }
        }
    }

    float3x3 tbn = reconstruct_tbn(in, is_front_face);
    float3 geo_n = tbn[2];
    float3 N = geo_n;
    if (kSpecHasNormalTex && (tex_flags & kStdTexFlagNormal) != 0u) {
        float3 n_ts = normal_tex.sample(linear_repeat, in.uv0).xyz * 2.0f - 1.0f;
        N = safe_norm3(tbn * n_ts, geo_n);
    }

    float roughness = clamp(mat.surface_params.x, 0.04f, 1.0f);
    float metallic = clamp(mat.surface_params.y, 0.0f, 1.0f);
    float reflectance = clamp(mat.surface_params.z, 0.0f, 1.0f);
    float mat_ao = 1.0f;
    if (kSpecHasOrmTex && (tex_flags & kStdTexFlagORM) != 0u) {
        float3 orm = orm_tex.sample(linear_repeat, in.uv0).rgb;
        mat_ao = mix(1.0f, orm.r, clamp(mat.surface_params.w, 0.0f, 1.0f));
        roughness = clamp(roughness * orm.g, 0.04f, 1.0f);
        metallic = clamp(metallic * orm.b, 0.0f, 1.0f);
    }

    float aa_rough = apply_specular_aa(roughness, geo_n);
    float clearcoat = kSpecHasClearcoat ? clamp(mat.clearcoat_and_flags.x, 0.0f, 1.0f) : 0.0f;
    float clearcoat_rough = clamp(mat.clearcoat_and_flags.y, 0.04f, 1.0f);

    float3 V = camera_view_dir_world(frame, in.world_pos);
    float3 f0 = mix(float3(compute_dielectric_f0(reflectance)), base_col.rgb, metallic);

    ScreenAuxSample saux = sample_screen_aux(frame, screen_ao_tex, linear_clamp, in.position.xy, N);
    float combined_ao = min(mat_ao, saux.screen_ao);

    float2 dfg;
    float3 energy_comp;
    IblResult ibl = evaluate_ibl(
        frame, ibl_cube, dfg_lut, linear_clamp,
        N, V, saux.diffuse_normal, base_col.rgb, f0, metallic, aa_rough,
        combined_ao, clearcoat, clearcoat_rough, dfg, energy_comp
    );

    float pre_exposure = frame.env_params.z;
    bool recv_shadows = (part.material_index_flags.w != 0u);
    int key_shadow_idx = (frame.key_light_dir_shadow.w >= -0.25f) ? int(frame.key_light_dir_shadow.w + 0.5f) : -1;

    float3 direct_total = float3(0.0f);
    float key_shadow_vis = 1.0f;
    uint light_count = get_active_light_count(frame, part);

    for (uint i = 0u; i < light_count; ++i) {
        uint lidx = get_active_light_index(part, light_indices, i);
        GpuLight light = lights[lidx];
        LightSample ls = evaluate_light(light, in.world_pos, pre_exposure);
        if (max(ls.illuminance.r, max(ls.illuminance.g, ls.illuminance.b)) <= 1e-6f) {
            continue;
        }
        float vis = 1.0f;
        if (recv_shadows && ls.shadow_idx >= 0) {
            vis = eval_shadow_vis_msl(
                frame, cascades, shadow_maps, linear_clamp, shadow_cmp,
                ls.shadow_idx, in.world_pos, geo_n, ls.L,
                light.shadow_bias_normal_penumbra.z, in.position.xy
            );
            if (ls.shadow_idx == key_shadow_idx) {
                vis = min(vis, saux.contact_shadow);
                key_shadow_vis = vis;
            }
        }
        SurfaceShadingResult brdf = evaluate_direct_pbr(
            N, V, ls.L, base_col.rgb, f0, metallic, aa_rough,
            energy_comp, clearcoat, clearcoat_rough, ls.illuminance * vis
        );
        direct_total += brdf.diffuse + brdf.specular;
    }

    float3 emissive = mat.emissive_color.rgb * mix(1.0f, pre_exposure, clamp(mat.emissive_color.w, 0.0f, 1.0f));
    if (kSpecHasEmissiveTex && (tex_flags & kStdTexFlagEmissive) != 0u) {
        emissive *= emissive_tex.sample(linear_repeat, in.uv0).rgb;
    }
    float3 indirect_total = ibl.diffuse + ibl.specular;
    float3 final_rgb = direct_total + indirect_total + emissive;

    uint debug_mode = frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth) {
        final_rgb = eval_linear_depth_vis(frame, in.world_pos);
    } else if (debug_mode != kDebugViewFinal) {
        final_rgb = apply_debug_view_mode(
            debug_mode, final_rgb, base_col.rgb, N, aa_rough, metallic,
            combined_ao, direct_total, indirect_total, key_shadow_vis, float3(0.0f)
        );
    }

    if ((part_flags & kPartFlagTransparent) != 0u) {
        float a = clamp(base_col.a, 0.0f, 1.0f);
        return float4(final_rgb * a, a);
    }
    return float4(final_rgb, a2c_coverage);
}

// ============================================================================
// Class 1: Generic Coordinate-Independent LayeredSurface Fragment Shader
// ============================================================================

fragment float4 fs_forward_layered_surface(
    ForwardVSOut                            in            [[stage_in]],
    constant FrameUniforms&                 frame         [[buffer(R3D_FB_FRAME)]],
    constant PartUniforms&                  part          [[buffer(R3D_FB_PART)]],
    device const GpuLight*                  lights        [[buffer(R3D_FB_LIGHTS)]],
    device const GpuShadowCascade*          cascades      [[buffer(R3D_FB_SHADOWS)]],
    device const GpuLayeredSurfaceMaterial* materials     [[buffer(R3D_FB_MATERIALS)]],
    device const uint*                      light_indices [[buffer(R3D_FB_LIGHT_INDICES)]],
    texturecube<float>                      ibl_cube      [[texture(R3D_FT_IBL_CUBE)]],
    texture2d<float>                        dfg_lut       [[texture(R3D_FT_DFG_LUT)]],
    texture2d<float>                        sss_lut       [[texture(R3D_FT_SSS_LUT)]],
    depth2d_array<float>                    shadow_maps   [[texture(R3D_FT_SHADOW_MAPS)]],
    texture2d<float>                        screen_ao_tex [[texture(R3D_FT_SCREEN_AO)]],
    sampler                                 linear_clamp  [[sampler(R3D_FS_LINEAR_CLAMP)]],
    sampler                                 shadow_cmp    [[sampler(R3D_FS_SHADOW_CMP)]],
    bool                                    is_front_face [[front_facing]]
) {
    GpuLayeredSurfaceMaterial mat = materials[part.material_index_flags.x];

    bool has_aux = (part.material_index_flags.z != 0u);
    float4 meta = in.aux0;
    float3 world_pos = in.world_pos;
    float3 p_ref = (has_aux && meta.w > 0.5f) ? meta.xyz : world_pos;
    float strain = (has_aux && meta.w > 1.05f) ? clamp(meta.w - 1.5f, -0.65f, 0.65f) : 0.0f;

    float4 masks = has_aux ? clamp(in.color0, float4(0.0f), float4(1.0f)) : float4(1.0f, 0.0f, 1.0f, 1.0f);
    float sss_mask = masks.r;
    float secondary_mask = masks.g;
    float translucency_mask = masks.b;
    float relief_mask = masks.a;

    float3 albedo = mix(mat.base_color_rough.rgb, mat.secondary_color_rough.rgb, secondary_mask);
    float base_rough = mix(mat.base_color_rough.w, mat.secondary_color_rough.w, secondary_mask);

    float3x3 tbn = reconstruct_tbn(in, is_front_face);
    float3 smooth_n = tbn[2];
    float3 world_micro_n = smooth_n;

    if (kSpecHasMicroRelief) {
        float relief_strength = clamp(mat.micro_relief_fuzz_pad.x, 0.0f, 2.0f) * relief_mask;
        if (relief_strength > 1e-3f) {
            float freq = clamp(mat.micro_relief_fuzz_pad.y, 10.0f, 4000.0f);
            float cells = voronoi_cells_3d(p_ref, freq);
            float strain_furrow = (strain < -0.02f)
                ? (noise3d(p_ref * (freq * 0.35f)) * clamp(-strain * 1.8f, 0.0f, 0.6f))
                : 0.0f;
            float height = (cells * 0.7f - strain_furrow) * (1.0f - clamp(strain * 0.8f, 0.0f, 0.5f));
            world_micro_n = perturb_normal_surface_gradient(world_pos, tbn, height, 0.00045f * relief_strength);
        }
    }

    float aa_rough = apply_specular_aa(clamp(base_rough, 0.05f, 0.96f), smooth_n);
    float coat_w = kSpecHasClearcoat ? clamp(mat.translucency_thickness_coat.z, 0.0f, 1.0f) : 0.0f;
    float coat_rough = clamp(apply_specular_aa(max(mat.translucency_thickness_coat.w, 0.05f), smooth_n), 0.05f, 0.65f);
    float3 f0 = float3(compute_dielectric_f0(mix(0.38f, 0.50f, coat_w)));

    float3 V = camera_view_dir_world(frame, world_pos);
    ScreenAuxSample saux = sample_screen_aux(frame, screen_ao_tex, linear_clamp, in.position.xy, smooth_n);

    float2 dfg;
    float3 energy_comp;
    IblResult ibl = evaluate_ibl(
        frame, ibl_cube, dfg_lut, linear_clamp,
        world_micro_n, V, saux.diffuse_normal, albedo, f0, 0.0f, aa_rough,
        saux.screen_ao, coat_w * 0.6f, coat_rough, dfg, energy_comp
    );

    float dn_len = length(r3d_fwidth(smooth_n));
    float dp_len = max(length(r3d_fwidth(world_pos)), 1e-4f);
    float curvature = clamp((dn_len / dp_len) * 0.0095f, 0.0f, 1.0f);

    float sss_eff = kSpecHasSubsurface ? clamp(mat.sss_color_strength.w * (0.35f + 0.65f * sss_mask), 0.0f, 1.35f) : 0.0f;
    float lut_blend = clamp(sss_eff, 0.0f, 1.0f);
    float translucency = kSpecHasSubsurface ? clamp(mat.translucency_thickness_coat.x * translucency_mask, 0.0f, 1.0f) : 0.0f;
    float thickness_scale = clamp(mat.translucency_thickness_coat.y, 0.25f, 3.0f);
    float3 sigma_a = (float3(1.05f) - clamp(mat.sss_color_strength.rgb, float3(0.05f), float3(0.98f))) * 48.0f;
    float thickness_m = mix(0.028f, 0.0045f, translucency) * thickness_scale;
    float3 beer_lambert = exp(-sigma_a * thickness_m);

    float ndotv = clamp(dot(world_micro_n, V), 0.0f, 1.0f);
    float fuzz_grazing = kSpecHasSubsurface
        ? (pow(max(1.0f - ndotv, 0.0f), 4.0f) * clamp(mat.micro_relief_fuzz_pad.z, 0.0f, 1.5f) * 0.08f * (1.0f - secondary_mask))
        : 0.0f;
    float3 fuzz_tint = mix(float3(0.92f, 0.88f, 0.84f), albedo + float3(0.10f), 0.5f);

    float pre_exposure = frame.env_params.z;
    bool recv_shadows = (part.material_index_flags.w != 0u);
    int key_shadow_idx = (frame.key_light_dir_shadow.w >= -0.25f) ? int(frame.key_light_dir_shadow.w + 0.5f) : -1;

    float3 direct_diffuse = float3(0.0f);
    float3 direct_specular = float3(0.0f);
    float3 direct_sss = float3(0.0f);
    float key_shadow_vis = 1.0f;

    uint light_count = get_active_light_count(frame, part);
    for (uint i = 0u; i < light_count; ++i) {
        uint lidx = get_active_light_index(part, light_indices, i);
        GpuLight light = lights[lidx];
        LightSample ls = evaluate_light(light, world_pos, pre_exposure);
        if (max(ls.illuminance.r, max(ls.illuminance.g, ls.illuminance.b)) <= 1e-6f) {
            continue;
        }
        float vis = 1.0f;
        if (recv_shadows && ls.shadow_idx >= 0) {
            vis = eval_shadow_vis_msl(
                frame, cascades, shadow_maps, linear_clamp, shadow_cmp,
                ls.shadow_idx, world_pos, smooth_n, ls.L,
                light.shadow_bias_normal_penumbra.z, in.position.xy
            );
            if (ls.shadow_idx == key_shadow_idx) {
                vis = min(vis, saux.contact_shadow);
                key_shadow_vis = vis;
            }
        }

        float3 lit_illum = ls.illuminance * vis;
        float ndotl_macro = dot(smooth_n, ls.L);
        float ndotl_micro = max(dot(world_micro_n, ls.L), 0.0f);

        float NoV = max(dot(world_micro_n, V), 1e-4f);
        float3 H = safe_norm3(V + ls.L, world_micro_n);
        float LoH = clamp(dot(ls.L, H), 0.0f, 1.0f);
        float3 F = F_Schlick(LoH, f0, 1.0f);

        float coat_atten = 1.0f;
        if (kSpecHasClearcoat && coat_w > 1e-3f && ndotl_macro > 1e-5f) {
            float3 H_s = safe_norm3(V + ls.L, smooth_n);
            float NoH_s = clamp(dot(smooth_n, H_s), 0.0f, 1.0f);
            float LoH_s = clamp(dot(ls.L, H_s), 0.0f, 1.0f);
            float cc_alpha = perceptual_to_alpha(coat_rough);
            float Dc = D_GGX(NoH_s, cc_alpha);
            float Vc = V_Kelemen(LoH_s);
            float Fc = F_Schlick_scalar(LoH_s, 0.04f, 1.0f) * coat_w;
            coat_atten = 1.0f - Fc;
            direct_specular += float3(Dc * Vc * Fc) * (lit_illum * max(ndotl_macro, 0.0f));
        }

        float3 eff_ndotl = float3(ndotl_micro);
        if (kSpecHasSubsurface && lut_blend > 1e-4f) {
            float3 lut_wrap = sss_lut.sample(linear_clamp, float2(ndotl_macro * 0.5f + 0.5f, curvature)).rgb;
            float3 tinted_wrap = mix(float3(dot(lut_wrap, float3(0.3333f))), lut_wrap * (mat.sss_color_strength.rgb + float3(0.35f)), 0.45f);
            eff_ndotl = mix(float3(ndotl_micro), tinted_wrap, lut_blend);
        }
        direct_diffuse += (albedo * (float3(1.0f) - F) * (coat_atten * kInvPi)) * eff_ndotl * lit_illum;

        if (ndotl_micro > 1e-5f) {
            float alpha = perceptual_to_alpha(aa_rough);
            float NoH = clamp(dot(world_micro_n, H), 0.0f, 1.0f);
            float D = D_GGX(NoH, alpha);
            float Vis = V_SmithGGXCorrelated(NoV, ndotl_micro, alpha);
            direct_specular += ((D * Vis) * F * energy_comp * coat_atten) * (lit_illum * ndotl_micro);
        }

        if (kSpecHasSubsurface) {
            float thin_gate = translucency * translucency;
            if (thin_gate > 1e-4f && ndotl_macro < 0.15f) {
                float back_n = clamp(-ndotl_macro, 0.0f, 1.0f);
                float back_v = pow(clamp(dot(V, -ls.L), 0.0f, 1.0f), 3.0f);
                float back_align = back_n * (0.45f + 0.55f * back_v);
                float trans_vis = (ls.shadow_idx >= 0 && recv_shadows) ? mix(0.22f * thin_gate, 1.0f, vis) : 1.0f;
                direct_sss += beer_lambert * albedo * mat.sss_color_strength.rgb
                    * (float3(1.0f) - F) * (coat_atten * back_align * thin_gate * sss_eff * kInvPi * 0.48f)
                    * (ls.illuminance * trans_vis);
            }

            if (fuzz_grazing > 1e-5f) {
                float asperity_l = smoothstep(-0.25f, 0.55f, ndotl_macro);
                direct_sss += fuzz_tint * (fuzz_grazing * asperity_l * coat_atten * kInvPi) * lit_illum;
            }
        }
    }

    float3 direct_total = direct_diffuse + direct_specular + direct_sss;
    float3 indirect_total = ibl.diffuse + ibl.specular;
    float3 final_rgb = direct_total + indirect_total;

    uint debug_mode = frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth) {
        final_rgb = eval_linear_depth_vis(frame, world_pos);
    } else if (debug_mode != kDebugViewFinal) {
        final_rgb = apply_debug_view_mode(
            debug_mode, final_rgb, albedo, world_micro_n, aa_rough, 0.0f,
            saux.screen_ao, direct_total, indirect_total, key_shadow_vis, direct_sss
        );
    }

    return float4(final_rgb, 1.0f);
}

// ============================================================================
// Class 2: Transparent Dielectric Shell & Liquid Meniscus (with AreaCatchlightDesc & Mucosal Zone)
// ============================================================================

fragment float4 fs_forward_dielectric_shell(
    ForwardVSOut                             in            [[stage_in]],
    constant FrameUniforms&                  frame         [[buffer(R3D_FB_FRAME)]],
    constant PartUniforms&                   part          [[buffer(R3D_FB_PART)]],
    device const GpuLight*                   lights        [[buffer(R3D_FB_LIGHTS)]],
    device const GpuDielectricShellMaterial* materials     [[buffer(R3D_FB_MATERIALS)]],
    device const uint*                       light_indices [[buffer(R3D_FB_LIGHT_INDICES)]],
    texturecube<float>                       ibl_cube      [[texture(R3D_FT_IBL_CUBE)]],
    texture2d<float>                         dfg_lut       [[texture(R3D_FT_DFG_LUT)]],
    sampler                                  linear_clamp  [[sampler(R3D_FS_LINEAR_CLAMP)]],
    bool                                     is_front_face [[front_facing]]
) {
    if (frame.light_count_shadow_count_debug_mode_flags.z != kDebugViewFinal) {
        r3d_discard();
    }

    GpuDielectricShellMaterial mat = materials[part.material_index_flags.x];
    uint shell_mode = uint(mat.tint_and_mode.w + 0.5f);

    float3 N = safe_norm3(in.world_normal, float3(0.0f, 0.0f, 1.0f));
    if (!is_front_face) {
        N = -N;
    }
    float3 V = camera_view_dir_world(frame, in.world_pos);
    float ndotv = clamp(dot(N, V), 0.0f, 1.0f);
    float om = 1.0f - ndotv;

    // CPU-precomputed normal-incidence Fresnel reflectance F0
    float f0_ior = mat.fresnel_and_opacity.x;
    float om2 = om * om;
    float fresnel = f0_ior + (1.0f - f0_ior) * (om2 * om2 * om);

    float min_op = clamp(mat.fresnel_and_opacity.z, 0.0f, 1.0f);
    float max_op = clamp(mat.fresnel_and_opacity.w, min_op, 1.0f);
    float3 tint = mat.tint_and_mode.rgb;
    float tint_peak = max(tint.r, max(tint.g, tint.b));

    float3 albedo;
    float base_alpha;
    float final_alpha;
    float roughness = clamp(mat.optical_params.y, 0.005f, 1.0f);
    float reflectance = sqrt(clamp(f0_ior / 0.16f, 0.04f, 1.0f));
    float clearcoat = kSpecHasClearcoat ? clamp(mat.optical_params.z, 0.0f, 1.0f) : 0.0f;
    float clearcoat_rough = clamp(mat.optical_params.w, 0.005f, 1.0f);
    float3 emissive = float3(0.0f);
    float3 spec_tint = (tint_peak > 1e-4f) ? tint : float3(1.0f);

    if (shell_mode == kShellModeLiquidMeniscus) {
        float fresnel3 = om * om * om;
        if (kSpecHasMucosalZone && mat.mucosal_params.w > 0.5f) {
            float is_caruncle = clamp(in.uv1.x, 0.0f, 1.0f);
            spec_tint = float3(1.0f);
            if (is_caruncle > 0.5f) {
                float gland_tex = noise2d(in.uv0 * 24.0f);
                albedo = mix(in.color0.rgb * 0.90f, in.color0.rgb * 1.18f + mat.mucosal_shift_refl.xyz, gland_tex);
                base_alpha = clamp(in.color0.a, 0.0f, 0.96f);
                final_alpha = base_alpha;
                roughness = mat.mucosal_params.x;
                clearcoat = kSpecHasClearcoat ? mat.mucosal_params.y : 0.0f;
                clearcoat_rough = mat.mucosal_params.z;
                reflectance = mat.mucosal_shift_refl.w;
            } else {
                float base_a = clamp(in.color0.a, min_op, 0.25f);
                base_alpha = clamp(base_a * 0.55f + 0.30f * fresnel3, min_op, max_op);
                final_alpha = base_alpha;
                albedo = tint;
                reflectance = max(reflectance, 0.78f);
            }
        } else {
            base_alpha = clamp(min_op + 0.32f * fresnel3, min_op, max_op);
            final_alpha = base_alpha;
            albedo = tint;
            reflectance = max(reflectance, 0.72f);
        }
    } else if (kSpecHasAreaCatchlights) {
        float4 catchlight = eval_composable_area_catchlights(N, V, in.uv0, mat);
        base_alpha = clamp(fresnel * 0.85f, min_op, min(max_op, 0.22f));
        final_alpha = clamp(base_alpha + catchlight.a, min_op, max_op);
        albedo = (tint_peak > 1e-4f) ? ((float3(1.0f) - tint) * 0.05f) : float3(0.0f);
        emissive = clamp(catchlight.rgb, float3(0.0f), float3(1.35f));
    } else {
        float4 hl = eval_area_softbox_highlight(
            N, V, mat.highlight_dir_intensity.xyz, clamp(mat.highlight_dir_intensity.w, 0.0f, 2.0f)
        );
        base_alpha = clamp(fresnel * 0.85f, min_op, min(max_op, 0.25f));
        final_alpha = clamp(base_alpha + hl.a, min_op, max_op);
        albedo = (tint_peak > 1e-4f) ? ((float3(1.0f) - tint) * 0.05f) : float3(0.0f);
        emissive = clamp(hl.rgb, float3(0.0f), float3(1.35f));
    }

    float aa_rough = apply_specular_aa(roughness, N);
    float3 f0 = float3(compute_dielectric_f0(reflectance));

    float2 dfg;
    float3 energy_comp;
    IblResult ibl = evaluate_ibl(
        frame, ibl_cube, dfg_lut, linear_clamp,
        N, V, N, albedo, f0, 0.0f, aa_rough,
        1.0f, clearcoat, clearcoat_rough, dfg, energy_comp
    );

    float pre_exposure = frame.env_params.z;
    float3 direct_diff = float3(0.0f);
    float3 direct_spec = float3(0.0f);
    float3 incident_illum_sum = float3(0.0f);
    uint light_count = get_active_light_count(frame, part);

    for (uint i = 0u; i < light_count; ++i) {
        uint lidx = get_active_light_index(part, light_indices, i);
        GpuLight light = lights[lidx];
        LightSample ls = evaluate_light(light, in.world_pos, pre_exposure);
        if (max(ls.illuminance.r, max(ls.illuminance.g, ls.illuminance.b)) <= 1e-6f) {
            continue;
        }
        incident_illum_sum += ls.illuminance * max(dot(N, ls.L), 0.0f);
        SurfaceShadingResult brdf = evaluate_direct_pbr(
            N, V, ls.L, albedo, f0, 0.0f, aa_rough,
            energy_comp, clearcoat, clearcoat_rough, ls.illuminance
        );
        direct_diff += brdf.diffuse;
        direct_spec += brdf.specular;
    }

    float scene_light_scale = clamp(
        luminance_rec709(incident_illum_sum) * 0.34f + frame.env_params.x * pre_exposure * 1.15f,
        0.0f,
        1.85f
    );
    float spec_weight = (shell_mode == kShellModeLiquidMeniscus)
        ? clamp(0.35f + 0.65f * final_alpha, 0.0f, 1.0f)
        : 1.0f;
    float3 premul_rgb = (direct_diff + ibl.diffuse) * base_alpha
        + (direct_spec + ibl.specular) * spec_weight * spec_tint
        + emissive * scene_light_scale;

    return float4(premul_rgb, final_alpha);
}

// ============================================================================
// Class 3: Generic WetSurface Fragment Shader
// ============================================================================

fragment float4 fs_forward_wet_surface(
    ForwardVSOut                        in            [[stage_in]],
    constant FrameUniforms&             frame         [[buffer(R3D_FB_FRAME)]],
    constant PartUniforms&              part          [[buffer(R3D_FB_PART)]],
    device const GpuLight*              lights        [[buffer(R3D_FB_LIGHTS)]],
    device const GpuShadowCascade*      cascades      [[buffer(R3D_FB_SHADOWS)]],
    device const GpuWetSurfaceMaterial* materials     [[buffer(R3D_FB_MATERIALS)]],
    device const uint*                  light_indices [[buffer(R3D_FB_LIGHT_INDICES)]],
    texturecube<float>                  ibl_cube      [[texture(R3D_FT_IBL_CUBE)]],
    texture2d<float>                    dfg_lut       [[texture(R3D_FT_DFG_LUT)]],
    depth2d_array<float>                shadow_maps   [[texture(R3D_FT_SHADOW_MAPS)]],
    texture2d<float>                    screen_ao_tex [[texture(R3D_FT_SCREEN_AO)]],
    sampler                             linear_clamp  [[sampler(R3D_FS_LINEAR_CLAMP)]],
    sampler                             shadow_cmp    [[sampler(R3D_FS_SHADOW_CMP)]],
    bool                                is_front_face [[front_facing]]
) {
    GpuWetSurfaceMaterial mat = materials[part.material_index_flags.x];
    bool has_aux = (part.material_index_flags.z != 0u);
    float4 masks = has_aux ? clamp(in.color0, float4(0.0f), float4(1.0f)) : float4(0.0f);
    float secondary_mix = masks.g;
    float wetness = clamp(mat.wetness_relief_cavity.x, 0.0f, 1.0f);
    float cavity_exp = clamp(mat.wetness_relief_cavity.w, 0.05f, 1.0f);

    float3 col = mix(mat.base_color_rough.rgb, mat.secondary_color_rough.rgb, secondary_mix);
    col *= mix(0.35f, 1.0f, cavity_exp);

    float3 world_pos = in.world_pos;
    float3x3 tbn = reconstruct_tbn(in, is_front_face);
    float3 base_n = tbn[2];
    float3 N = base_n;

    if (kSpecHasMicroRelief) {
        float relief_str = clamp(mat.wetness_relief_cavity.z, 0.0f, 2.0f);
        if (relief_str > 1e-3f) {
            float micro = voronoi_cells_2d(in.uv0, 140.0f) * 0.65f + (noise2d(in.uv0 * 320.0f) - 0.5f) * 0.35f;
            N = perturb_normal_surface_gradient(world_pos, tbn, micro, 0.00042f * relief_str * cavity_exp);
        }
    }

    float base_rough = mix(mat.base_color_rough.w, mat.secondary_color_rough.w, secondary_mix);
    float roughness = apply_specular_aa(clamp(mix(base_rough, base_rough * 0.55f, wetness), 0.05f, 0.90f), base_n);
    float reflectance = mix(0.38f, 0.56f, wetness * cavity_exp);
    float3 f0 = float3(compute_dielectric_f0(reflectance));
    float wet_coat = kSpecHasClearcoat ? clamp(wetness * cavity_exp * 0.75f, 0.0f, 0.90f) : 0.0f;
    float wet_coat_rough = clamp(mat.wetness_relief_cavity.y, 0.03f, 0.45f);
    float sss_strength = kSpecHasSubsurface ? clamp(mat.sss_color_strength.w, 0.0f, 1.0f) : 0.0f;
    float3 sss_color = mat.sss_color_strength.rgb * (0.45f * cavity_exp);

    float3 V = camera_view_dir_world(frame, world_pos);
    ScreenAuxSample saux = sample_screen_aux(frame, screen_ao_tex, linear_clamp, in.position.xy, N);
    float combined_ao = min(cavity_exp, saux.screen_ao);

    float2 dfg;
    float3 energy_comp;
    IblResult ibl = evaluate_ibl(
        frame, ibl_cube, dfg_lut, linear_clamp,
        N, V, saux.diffuse_normal, col, f0, 0.0f, roughness,
        combined_ao, wet_coat, wet_coat_rough, dfg, energy_comp
    );

    float pre_exposure = frame.env_params.z;
    bool recv_shadows = (part.material_index_flags.w != 0u);
    int key_shadow_idx = (frame.key_light_dir_shadow.w >= -0.25f) ? int(frame.key_light_dir_shadow.w + 0.5f) : -1;

    float3 direct_total = float3(0.0f);
    float3 direct_sss = float3(0.0f);
    float key_shadow_vis = 1.0f;
    uint light_count = get_active_light_count(frame, part);

    for (uint i = 0u; i < light_count; ++i) {
        uint lidx = get_active_light_index(part, light_indices, i);
        GpuLight light = lights[lidx];
        LightSample ls = evaluate_light(light, world_pos, pre_exposure);
        if (max(ls.illuminance.r, max(ls.illuminance.g, ls.illuminance.b)) <= 1e-6f) {
            continue;
        }
        float vis = 1.0f;
        if (recv_shadows && ls.shadow_idx >= 0) {
            vis = eval_shadow_vis_msl(
                frame, cascades, shadow_maps, linear_clamp, shadow_cmp,
                ls.shadow_idx, world_pos, base_n, ls.L,
                light.shadow_bias_normal_penumbra.z, in.position.xy
            );
            if (ls.shadow_idx == key_shadow_idx) {
                vis = min(vis, saux.contact_shadow);
                key_shadow_vis = vis;
            }
        }
        float3 lit_illum = ls.illuminance * vis;
        SurfaceShadingResult brdf = evaluate_direct_pbr(
            N, V, ls.L, col, f0, 0.0f, roughness,
            energy_comp, wet_coat, wet_coat_rough, lit_illum
        );
        direct_total += brdf.diffuse + brdf.specular;
        if (kSpecHasSubsurface && sss_strength > 1e-3f) {
            direct_sss += evaluate_subsurface_lobe(N, V, ls.L, sss_strength * 0.5f, 10.5f, sss_color, lit_illum);
        }
    }

    float3 indirect_total = ibl.diffuse + ibl.specular;
    float3 final_rgb = direct_total + direct_sss + indirect_total;

    uint debug_mode = frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth) {
        final_rgb = eval_linear_depth_vis(frame, world_pos);
    } else if (debug_mode != kDebugViewFinal) {
        final_rgb = apply_debug_view_mode(
            debug_mode, final_rgb, col, N, roughness, 0.0f,
            combined_ao, direct_total, indirect_total, key_shadow_vis, direct_sss
        );
    }

    return float4(final_rgb, 1.0f);
}

// ============================================================================
// Class 4: Cylindrical Marschner / Chiang + Dual-Scattering Fiber Shader
// ============================================================================

namespace {

inline float3 hsv_to_rgb_linear(float h_deg_01, float s, float v) {
    float3 k = float3(1.0f, 2.0f / 3.0f, 1.0f / 3.0f);
    float3 p = abs(fract(float3(h_deg_01) + k) * 6.0f - 3.0f);
    float3 srgb = v * mix(float3(1.0f), clamp(p - 1.0f, float3(0.0f), float3(1.0f)), s);
    return srgb_to_linear(srgb);
}

inline float3 coverage_heatmap_linear(float cov) {
    float t = clamp(cov, 0.0f, 1.0f);
    float3 c0 = float3(0.08f, 0.06f, 0.34f);
    float3 c1 = float3(0.05f, 0.58f, 0.88f);
    float3 c2 = float3(0.14f, 0.82f, 0.44f);
    float3 c3 = float3(0.98f, 0.78f, 0.14f);
    float3 c4 = float3(1.00f, 0.99f, 0.96f);
    float3 srgb;
    if (t < 0.25f) {
        srgb = mix(c0, c1, t * 4.0f);
    } else if (t < 0.50f) {
        srgb = mix(c1, c2, (t - 0.25f) * 4.0f);
    } else if (t < 0.75f) {
        srgb = mix(c2, c3, (t - 0.50f) * 4.0f);
    } else {
        srgb = mix(c3, c4, (t - 0.75f) * 4.0f);
    }
    return srgb_to_linear(srgb);
}

struct FiberEvalOutput {
    float3 color;
    float  coverage;
    bool   force_opaque_quad;
};

inline FiberEvalOutput evaluate_fiber_fragment(
    ForwardVSOut                   in,
    constant FrameUniforms&        frame,
    constant PartUniforms&         part,
    device const GpuLight*         lights,
    device const GpuShadowCascade* cascades,
    device const GpuFiberMaterial* materials,
    device const uint*             light_indices,
    texturecube<float>             ibl_cube,
    depth2d_array<float>           shadow_maps,
    texture2d<float>               screen_ao_tex,
    sampler                        linear_clamp,
    sampler                        shadow_cmp,
    bool                           is_front_face,
    float2                         dTdx_dy_var,
    bool                           is_fringe_pass
) {
    GpuFiberMaterial mat = materials[part.material_index_flags.x];

    float3 T = safe_norm3(in.aux0.xyz, float3(0.0f, -1.0f, 0.0f));
    float subpx_cov = clamp(in.aux0.w, 0.0f, 1.0f);
    float opt_diam_px = max(in.aux1.x, 0.0f);
    float raster_diam_px = max(in.aux1.y, 0.0f);
    int profile_id = int(floor(max(in.uv1.y, 0.0f) + 1e-4f));
    float strand_seed = fract(max(in.uv1.y, 0.0f));

    float3 T_cortex = clamp(in.color0.rgb, float3(0.002f), float3(0.965f));
    float strand_var = clamp(in.color0.a, 0.0f, 1.0f);
    float u_across = clamp(in.uv0.x, 0.0f, 1.0f);
    float v_along = clamp(in.uv0.y, 0.0f, 1.0f);
    float canopy_exp = clamp(in.uv1.x, 0.08f, 1.0f);
    float stylize = clamp(mat.hair_params.w, 0.0f, 1.0f);

    float3 V = camera_view_dir_world(frame, in.world_pos);
    float3 N_macro = safe_norm3(in.world_normal, float3(0.0f, 1.0f, 0.0f));
    if (profile_id < 10 && !is_front_face) {
        N_macro = -N_macro;
    }

    float h = u_across * 2.0f - 1.0f;
    float3 S_lat = safe_norm3(in.world_bitangent, safe_norm3(cross(T, V), float3(1.0f, 0.0f, 0.0f)));
    float3 N_cam = safe_norm3(V - T * dot(V, T), N_macro);
    float cyl_z = sqrt(max(1.0f - h * h, 0.04f));
    float3 N_cyl = safe_norm3(N_cam * cyl_z + S_lat * h, N_cam);

    float coverage = 1.0f;
    if (profile_id >= 10) {
        coverage = eval_cylindrical_fiber_coverage(
            u_across,
            v_along,
            subpx_cov,
            opt_diam_px,
            profile_id,
            stylize,
            raster_diam_px
        );
        if (profile_id == 13) {
            float grazing = pow(clamp(1.0f - abs(dot(N_macro, V)), 0.0f, 1.0f), 2.15f);
            coverage *= clamp(0.10f + 0.88f * grazing, 0.0f, 0.90f);
        }
    } else {
        float edge_envelope = sin(u_across * kPi);
        float tip_fade = 1.0f - smoothstep(0.66f, 1.0f, v_along) * mix(0.82f, 0.35f, stylize);
        coverage = clamp(edge_envelope * tip_fade * 1.38f, 0.0f, 1.0f);
    }

    uint debug_mode = frame.light_count_shadow_count_debug_mode_flags.z;
    FiberEvalOutput res;

    if (debug_mode == kDebugViewFiberGeometry) {
        if (is_fringe_pass || subpx_cov <= 0.001f) {
            res.color = float3(0.0f); res.coverage = 0.0f; res.force_opaque_quad = true;
            return res;
        }
        float border = smoothstep(0.76f, 0.94f, abs(h));
        float center_axis = 1.0f - smoothstep(0.0f, 0.14f, abs(h));
        float3 geo_srgb = mix(float3(0.16f, 0.62f, 0.92f), float3(0.98f, 0.96f, 0.32f), center_axis * 0.65f);
        geo_srgb = mix(geo_srgb, float3(0.98f, 0.36f, 0.24f), border * 0.85f);
        res.color = srgb_to_linear(geo_srgb); res.coverage = 1.0f; res.force_opaque_quad = true;
        return res;
    }
    if (debug_mode == kDebugViewFiberCoverage) {
        if (is_fringe_pass || coverage <= 0.002f) {
            res.color = float3(0.0f); res.coverage = 0.0f; res.force_opaque_quad = true;
            return res;
        }
        res.color = coverage_heatmap_linear(coverage); res.coverage = 1.0f; res.force_opaque_quad = true;
        return res;
    }
    if (debug_mode == kDebugViewFiberStrandId) {
        if (is_fringe_pass || coverage <= 0.015f) {
            res.color = float3(0.0f); res.coverage = 0.0f; res.force_opaque_quad = true;
            return res;
        }
        float hue = fract(strand_seed * 7.61803399f + strand_var * 3.14159f + float(profile_id) * 0.23f);
        float seg_idx = floor(v_along * 14.0f);
        float seg_band = (r3d_fmod(seg_idx, 2.0f) < 0.5f) ? 0.96f : 0.56f;
        res.color = hsv_to_rgb_linear(hue, 0.82f, seg_band); res.coverage = 1.0f; res.force_opaque_quad = true;
        return res;
    }

    if (is_fringe_pass) {
        if (coverage >= 0.96f || coverage <= 0.002f) {
            res.color = float3(0.0f); res.coverage = 0.0f; res.force_opaque_quad = false;
            return res;
        }
    } else {
        if (coverage < 0.96f) {
            res.color = float3(0.0f); res.coverage = 0.0f; res.force_opaque_quad = false;
            return res;
        }
    }

    float3 A_ms_env = min((T_cortex * 0.32f) / max(float3(1.0f) - T_cortex * 0.65f, float3(0.10f)), float3(0.92f));
    if (debug_mode == kDebugViewFiberFlatUnlit) {
        res.color = A_ms_env; res.coverage = coverage; res.force_opaque_quad = false;
        return res;
    }
    if (debug_mode == kDebugViewLinearDepth) {
        res.color = eval_linear_depth_vis(frame, in.world_pos); res.coverage = coverage; res.force_opaque_quad = false;
        return res;
    }

    float base_r = (mat.coverage_params.z > 0.05f) ? mat.coverage_params.z : 0.27f;
    if (profile_id == 11) {
        base_r = clamp(base_r + 0.07f, 0.16f, 0.46f);
    } else if (profile_id == 12) {
        base_r = clamp(base_r + 0.05f, 0.16f, 0.44f);
    } else if (profile_id == 13) {
        base_r = 0.34f;
    }
    float raw_long_r = clamp(mix(base_r, 0.44f, stylize) + (strand_var - 0.5f) * 0.04f, 0.10f, 0.48f);
    float tang_aa_var = clamp(dTdx_dy_var.x + dTdx_dy_var.y, 0.0f, 0.14f);
    float long_rough = clamp(sqrt(raw_long_r * raw_long_r + tang_aa_var), 0.11f, 0.55f);
    float strand_glint = (strand_seed - 0.5f) * (1.0f - stylize * 0.5f);

    float sheen_scale = clamp(mat.hair_params.x, 0.0f, 2.0f)
        * ((profile_id == 12) ? 0.26f : ((profile_id == 11) ? 0.52f : 0.90f));
    float trt_scale   = clamp(mat.hair_params.y, 0.1f, 2.0f) * ((profile_id == 12) ? 0.65f : 1.05f);
    float tt_scale    = clamp(mat.hair_light_hint.w, 0.0f, 1.25f) * ((profile_id == 13) ? 1.20f : 1.0f);

    float root_depth = (1.0f - smoothstep(0.0f, 0.18f, v_along)) * ((profile_id == 10) ? 1.15f : 0.55f);
    ScreenAuxSample saux = sample_screen_aux(frame, screen_ao_tex, linear_clamp, in.position.xy, N_macro);
    float env_occ_layers = (1.0f - canopy_exp) * 2.0f + root_depth + (1.0f - saux.screen_ao) * 1.1f;
    float3 trans_env_base = clamp(T_cortex * 0.88f + float3(0.08f), float3(0.09f), float3(0.94f));
    float3 env_trans_filter = pow(trans_env_base, float3(env_occ_layers * 0.68f));
    float spec_env_occ = clamp(canopy_exp * (0.45f + 0.55f * saux.screen_ao) * (1.0f - root_depth * 0.42f), 0.06f, 1.0f);

    float ibl_scale = frame.env_params.x * frame.env_params.z;
    float3 sh_irrad = eval_sh_diffuse_irradiance(frame, safe_norm3(mix(N_cyl, N_macro, 0.62f), N_macro), frame.env_params.y) * ibl_scale;
    float3 ibl_diffuse = sh_irrad * A_ms_env * env_trans_filter;

    float3 N_aniso = safe_norm3(N_cam - T * (-0.045f + strand_glint * 0.02f), N_cyl);
    float3 R_aniso = reflect(-V, N_aniso);
    float3 R_env = rotate_y(R_aniso, -frame.env_params.y);
    float max_mip = float(max(frame.post_flags_and_counts.y, 1u) - 1u);
    float ibl_mip = clamp(sqrt(long_rough * 1.35f) * max_mip, 1.5f, max_mip);
    float3 env_spec_rad = ibl_cube.sample(linear_clamp, R_env, level(ibl_mip)).rgb * ibl_scale;
    float env_luma = luminance_rec709(env_spec_rad);
    env_spec_rad = mix(float3(env_luma), env_spec_rad, 0.32f);
    float cos_v_cyl = clamp(dot(N_aniso, V), 0.08f, 1.0f);
    float F_env = 0.0465f + (0.24f - 0.0465f) * pow(1.0f - cos_v_cyl, 4.0f);
    float3 ibl_specular = env_spec_rad * (F_env * spec_env_occ * sheen_scale * 0.10f * cyl_z);
    float3 indirect_total = ibl_diffuse + ibl_specular;

    float pre_exposure = frame.env_params.z;
    bool recv_shadows = (part.material_index_flags.w != 0u);
    int key_shadow_idx = (frame.key_light_dir_shadow.w >= -0.25f) ? int(frame.key_light_dir_shadow.w + 0.5f) : -1;

    float3 direct_diffuse = float3(0.0f);
    float3 direct_specular = float3(0.0f);
    float3 direct_transmission = float3(0.0f);
    float key_shadow_vis = 1.0f;
    uint light_count = get_active_light_count(frame, part);

    for (uint i = 0u; i < light_count; ++i) {
        uint lidx = get_active_light_index(part, light_indices, i);
        GpuLight light = lights[lidx];
        LightSample ls = evaluate_light(light, in.world_pos, pre_exposure);
        if (max(ls.illuminance.r, max(ls.illuminance.g, ls.illuminance.b)) <= 1e-6f) {
            continue;
        }
        float vis = 1.0f;
        if (recv_shadows && ls.shadow_idx >= 0) {
            vis = eval_fiber_shadow_vis_msl(
                frame, cascades, shadow_maps, shadow_cmp,
                ls.shadow_idx, in.world_pos, N_macro, ls.L,
                in.position.xy
            );
            if (ls.shadow_idx == key_shadow_idx) {
                vis = min(vis, mix(1.0f, saux.contact_shadow, 0.55f));
                key_shadow_vis = vis;
            }
        }
        float min_trans_floor = dot(T_cortex, float3(0.3333f)) * 0.24f;
        float eff_vis = mix(min_trans_floor, 1.0f, vis);

        HairBcsdfLobes lobes = eval_marschner_chiang_hair_lobes(
            T,
            N_macro,
            V,
            ls.L,
            T_cortex,
            long_rough,
            h,
            canopy_exp * (1.0f - root_depth * 0.38f),
            strand_glint,
            sheen_scale,
            trt_scale,
            tt_scale,
            ls.illuminance * eff_vis
        );
        direct_diffuse      += lobes.diffuse;
        direct_specular     += lobes.specular;
        direct_transmission += lobes.transmission;
    }

    float3 direct_total = direct_diffuse + direct_specular + direct_transmission;
    float3 final_rgb = direct_total + indirect_total;

    if (debug_mode != kDebugViewFinal) {
        if (debug_mode == kDebugViewFiberDiffuse) {
            final_rgb = direct_diffuse + ibl_diffuse;
        } else if (debug_mode == kDebugViewFiberSpecular) {
            final_rgb = direct_specular + ibl_specular;
        } else if (debug_mode == kDebugViewFiberTransmission) {
            final_rgb = direct_transmission;
        } else {
            final_rgb = apply_debug_view_mode(
                debug_mode, final_rgb, A_ms_env, N_cyl, long_rough, 0.0f,
                spec_env_occ, direct_total, indirect_total, key_shadow_vis, direct_transmission
            );
        }
    }

    res.color = final_rgb;
    res.coverage = coverage;
    res.force_opaque_quad = false;
    return res;
}

} // namespace

fragment float4 fs_forward_fiber_core(
    ForwardVSOut                   in            [[stage_in]],
    constant FrameUniforms&        frame         [[buffer(R3D_FB_FRAME)]],
    constant PartUniforms&         part          [[buffer(R3D_FB_PART)]],
    device const GpuLight*         lights        [[buffer(R3D_FB_LIGHTS)]],
    device const GpuShadowCascade* cascades      [[buffer(R3D_FB_SHADOWS)]],
    device const GpuFiberMaterial* materials     [[buffer(R3D_FB_MATERIALS)]],
    device const uint*             light_indices [[buffer(R3D_FB_LIGHT_INDICES)]],
    texturecube<float>             ibl_cube      [[texture(R3D_FT_IBL_CUBE)]],
    texture2d<float>               dfg_lut       [[texture(R3D_FT_DFG_LUT)]],
    depth2d_array<float>           shadow_maps   [[texture(R3D_FT_SHADOW_MAPS)]],
    texture2d<float>               screen_ao_tex [[texture(R3D_FT_SCREEN_AO)]],
    sampler                        linear_clamp  [[sampler(R3D_FS_LINEAR_CLAMP)]],
    sampler                        shadow_cmp    [[sampler(R3D_FS_SHADOW_CMP)]],
    bool                           is_front_face [[front_facing]]
) {
    (void)dfg_lut;
    float3 T_q = safe_norm3(in.aux0.xyz, float3(0.0f, -1.0f, 0.0f));
    float3 dTdx = r3d_dfdx(T_q);
    float3 dTdy = r3d_dfdy(T_q);
    float2 t_var = float2(0.30f * dot(dTdx, dTdx), 0.30f * dot(dTdy, dTdy));

    FiberEvalOutput ev = evaluate_fiber_fragment(
        in, frame, part, lights, cascades, materials, light_indices,
        ibl_cube, shadow_maps, screen_ao_tex, linear_clamp, shadow_cmp, is_front_face, t_var, false
    );

    if (ev.force_opaque_quad) {
        if (ev.coverage <= 0.001f) {
            r3d_discard();
        }
        return float4(ev.color, 1.0f);
    }

    if (ev.coverage < 0.96f) {
        r3d_discard();
    }
    return float4(ev.color, 1.0f);
}

fragment float4 fs_forward_fiber_fringe(
    ForwardVSOut                   in            [[stage_in]],
    constant FrameUniforms&        frame         [[buffer(R3D_FB_FRAME)]],
    constant PartUniforms&         part          [[buffer(R3D_FB_PART)]],
    device const GpuLight*         lights        [[buffer(R3D_FB_LIGHTS)]],
    device const GpuShadowCascade* cascades      [[buffer(R3D_FB_SHADOWS)]],
    device const GpuFiberMaterial* materials     [[buffer(R3D_FB_MATERIALS)]],
    device const uint*             light_indices [[buffer(R3D_FB_LIGHT_INDICES)]],
    texturecube<float>             ibl_cube      [[texture(R3D_FT_IBL_CUBE)]],
    texture2d<float>               dfg_lut       [[texture(R3D_FT_DFG_LUT)]],
    depth2d_array<float>           shadow_maps   [[texture(R3D_FT_SHADOW_MAPS)]],
    texture2d<float>               screen_ao_tex [[texture(R3D_FT_SCREEN_AO)]],
    sampler                        linear_clamp  [[sampler(R3D_FS_LINEAR_CLAMP)]],
    sampler                        shadow_cmp    [[sampler(R3D_FS_SHADOW_CMP)]],
    bool                           is_front_face [[front_facing]]
) {
    (void)dfg_lut;
    float3 T_q = safe_norm3(in.aux0.xyz, float3(0.0f, -1.0f, 0.0f));
    float3 dTdx = r3d_dfdx(T_q);
    float3 dTdy = r3d_dfdy(T_q);
    float2 t_var = float2(0.30f * dot(dTdx, dTdx), 0.30f * dot(dTdy, dTdy));

    FiberEvalOutput ev = evaluate_fiber_fragment(
        in, frame, part, lights, cascades, materials, light_indices,
        ibl_cube, shadow_maps, screen_ao_tex, linear_clamp, shadow_cmp, is_front_face, t_var, true
    );

    if (ev.force_opaque_quad || ev.coverage >= 0.96f || ev.coverage <= 0.002f) {
        r3d_discard();
    }
    float a = clamp(ev.coverage, 0.0f, 1.0f);
    return float4(ev.color * a, a);
}

// ============================================================================
// Class 5: Unlit Gizmos, Overlays & Debug Meshes
// ============================================================================

fragment float4 fs_forward_unlit(
    ForwardVSOut                   in            [[stage_in]],
    constant FrameUniforms&        frame         [[buffer(R3D_FB_FRAME)]],
    constant PartUniforms&         part          [[buffer(R3D_FB_PART)]],
    device const GpuUnlitMaterial* materials     [[buffer(R3D_FB_MATERIALS)]],
    texture2d<float>               albedo_tex    [[texture(R3D_FT_ALBEDO_TEX)]],
    sampler                        linear_repeat [[sampler(R3D_FS_LINEAR_REPEAT)]]
) {
    GpuUnlitMaterial mat = materials[part.material_index_flags.x];
    float4 col = mat.color;
    if (mat.params.y > 0.5f) {
        col *= in.color0;
    }
    if (kSpecHasAlbedoTex && mat.params.z > 0.5f) {
        col *= albedo_tex.sample(linear_repeat, in.uv0);
    }

    uint frame_flags = frame.light_count_shadow_count_debug_mode_flags.w;
    uint part_flags = part.light_slice_and_ids.w;
    float a2c_cov = 1.0f;
    if (kSpecAlphaMasked) {
        float cutoff = mat.params.w;
        bool use_a2c = ((part_flags & kPartFlagAlphaToCoverage) != 0u) && ((frame_flags & kFrameFlagMSAAActive) != 0u);
        if (cutoff > 0.001f) {
            if (use_a2c) {
                a2c_cov = clamp((col.a - cutoff) / max(r3d_fwidth(col.a), 1e-4f) + 0.5f, 0.0f, 1.0f);
                if (a2c_cov <= 1e-3f) {
                    r3d_discard();
                }
            } else if (col.a < cutoff) {
                r3d_discard();
            }
        }
    }

    float scale = mix(1.0f, frame.env_params.z, clamp(mat.params.x, 0.0f, 1.0f));
    float3 rgb = col.rgb * scale;
    uint debug_mode = frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth) {
        rgb = eval_linear_depth_vis(frame, in.world_pos);
    } else if (debug_mode != kDebugViewFinal) {
        float3 n = safe_norm3(in.world_normal, float3(0.0f, 1.0f, 0.0f));
        rgb = apply_debug_view_mode(
            debug_mode, rgb, col.rgb, n, 1.0f, 0.0f,
            1.0f, rgb, float3(0.0f), 1.0f, float3(0.0f)
        );
    }
    if ((part_flags & kPartFlagTransparent) != 0u) {
        float a = clamp(col.a, 0.0f, 1.0f);
        return float4(rgb * a, a);
    }
    return float4(rgb, a2c_cov);
}

// ============================================================================
// Class 6: ComposableTissue Fragment Shader (Beer-Lambert + 20-Segment Tubular + Landmarks)
// ============================================================================

fragment float4 fs_forward_composable_tissue(
    ForwardVSOut                             in            [[stage_in]],
    constant FrameUniforms&                  frame         [[buffer(R3D_FB_FRAME)]],
    constant PartUniforms&                   part          [[buffer(R3D_FB_PART)]],
    device const GpuLight*                   lights        [[buffer(R3D_FB_LIGHTS)]],
    device const GpuShadowCascade*           cascades      [[buffer(R3D_FB_SHADOWS)]],
    device const GpuComposableTissueMaterial* materials    [[buffer(R3D_FB_MATERIALS)]],
    device const uint*                       light_indices [[buffer(R3D_FB_LIGHT_INDICES)]],
    texturecube<float>                       ibl_cube      [[texture(R3D_FT_IBL_CUBE)]],
    texture2d<float>                         dfg_lut       [[texture(R3D_FT_DFG_LUT)]],
    texture2d<float>                         skin_sss_lut  [[texture(R3D_FT_SSS_LUT)]],
    depth2d_array<float>                     shadow_maps   [[texture(R3D_FT_SHADOW_MAPS)]],
    texture2d<float>                         screen_ao_tex [[texture(R3D_FT_SCREEN_AO)]],
    sampler                                  linear_clamp  [[sampler(R3D_FS_LINEAR_CLAMP)]],
    sampler                                  shadow_cmp    [[sampler(R3D_FS_SHADOW_CMP)]],
    bool                                     is_front_face [[front_facing]]
) {
    uint mat_idx = part.material_index_flags.x;
    bool has_aux = (part.material_index_flags.z != 0u);
    float3 world_pos = in.world_pos;
    float3x3 tbn = reconstruct_tbn(in, is_front_face);
    float3 V = camera_view_dir_world(frame, world_pos);

    ComposableTissueEval ev;
    R3D_EVAL_COMPOSABLE_TISSUE_SURFACE(
        materials[mat_idx], world_pos, tbn, V, has_aux, in.aux0, in.color0, in.uv1, ev
    );

    ScreenAuxSample saux = sample_screen_aux(frame, screen_ao_tex, linear_clamp, in.position.xy, ev.smooth_n);
    float combined_ao = min(ev.raw_ao, saux.screen_ao);

    float2 dfg;
    float3 energy_comp;
    IblResult ibl = evaluate_ibl(
        frame, ibl_cube, dfg_lut, linear_clamp,
        ev.world_micro_n, V, saux.diffuse_normal, ev.lit_albedo, ev.f0, 0.0f, ev.aa_rough,
        combined_ao, ev.sebum_cc, ev.sebum_cc_rough, dfg, energy_comp
    );
    // Stage 8B: Rough-surface corneocyte & vellus grazing Fresnel micro-occlusion on IBL specular
    float ibl_nov = clamp(dot(ev.world_micro_n, V), 0.0f, 1.0f);
    ibl.specular *= mix(ev.f90, 1.0f, pow(ibl_nov, 0.65f));

    float pre_exposure = frame.env_params.z;
    bool recv_shadows = (part.material_index_flags.w != 0u);
    int key_shadow_idx = (frame.key_light_dir_shadow.w >= -0.25f) ? int(frame.key_light_dir_shadow.w + 0.5f) : -1;

    float3 direct_diffuse = float3(0.0f);
    float3 direct_specular = float3(0.0f);
    float3 direct_sss = float3(0.0f);
    float key_shadow_vis = 1.0f;

    uint light_count = get_active_light_count(frame, part);
    for (uint i = 0u; i < light_count; ++i) {
        uint lidx = get_active_light_index(part, light_indices, i);
        GpuLight light = lights[lidx];
        LightSample ls = evaluate_light(light, world_pos, pre_exposure);
        if (max(ls.illuminance.r, max(ls.illuminance.g, ls.illuminance.b)) <= 1e-6f) {
            continue;
        }

        float vis = 1.0f;
        if (recv_shadows && ls.shadow_idx >= 0) {
            vis = eval_shadow_vis_msl(
                frame, cascades, shadow_maps, linear_clamp, shadow_cmp,
                ls.shadow_idx, world_pos, ev.smooth_n, ls.L,
                light.shadow_bias_normal_penumbra.z, in.position.xy
            );
            if (ls.shadow_idx == key_shadow_idx) {
                vis = min(vis, saux.contact_shadow);
                key_shadow_vis = vis;
            }
        }

        float3 lit_illum = ls.illuminance * vis;
        float ndotl_macro = dot(ev.smooth_n, ls.L);
        float ndotl_micro = max(dot(ev.world_micro_n, ls.L), 0.0f);

        float NoV = max(dot(ev.world_micro_n, V), 1e-4f);
        float3 H = safe_norm3(V + ls.L, ev.world_micro_n);
        float LoH = clamp(dot(ls.L, H), 0.0f, 1.0f);
        float3 F = F_Schlick(LoH, ev.f0, ev.f90);

        float coat_atten = 1.0f;
        if (kSpecHasClearcoat && ev.sebum_cc > 1e-3f && ndotl_macro > 1e-5f) {
            float ndotl_coat = max(dot(ev.coat_n, ls.L), 0.0f);
            if (ndotl_coat > 1e-5f) {
                float NoV_c = max(dot(ev.coat_n, V), 1e-4f);
                float3 H_c = safe_norm3(V + ls.L, ev.coat_n);
                float NoH_c = clamp(dot(ev.coat_n, H_c), 0.0f, 1.0f);
                float LoH_c = clamp(dot(ls.L, H_c), 0.0f, 1.0f);
                float cc_alpha = perceptual_to_alpha(ev.sebum_cc_rough);
                float Dc = D_GGX(NoH_c, cc_alpha);
                float Vc = V_SmithGGXCorrelated(NoV_c, ndotl_coat, cc_alpha);
                float Fc = F_Schlick_scalar(LoH_c, ev.coat_f0, ev.coat_f90) * ev.sebum_cc;
                coat_atten = 1.0f - Fc;
                direct_specular += float3(Dc * Vc * Fc) * (lit_illum * ndotl_coat);
            }
        }

        float3 eff_ndotl = float3(ndotl_micro);
        if (kSpecHasSubsurface && ev.lut_blend > 1e-4f) {
            float3 lut_wrap = skin_sss_lut.sample(linear_clamp, float2(ndotl_macro * 0.5f + 0.5f, ev.curvature)).rgb;
            eff_ndotl = mix(float3(ndotl_micro), lut_wrap, ev.lut_blend);
        }
        direct_diffuse += (ev.lit_albedo * (float3(1.0f) - F) * (coat_atten * kInvPi)) * eff_ndotl * lit_illum;

        if (ndotl_micro > 1e-5f) {
            float alpha = perceptual_to_alpha(ev.aa_rough);
            float NoH = clamp(dot(ev.world_micro_n, H), 0.0f, 1.0f);
            float D = D_GGX(NoH, alpha);
            float Vis = V_SmithGGXCorrelated(NoV, ndotl_micro, alpha);
            direct_specular += ((D * Vis) * F * energy_comp * coat_atten) * (lit_illum * ndotl_micro);
        }

        if (kSpecHasSubsurface) {
            if (ev.thin_gate > 1e-4f && ndotl_macro < 0.15f) {
                float back_n = clamp(-ndotl_macro, 0.0f, 1.0f);
                float back_v = pow(clamp(dot(V, -ls.L), 0.0f, 1.0f), 3.0f);
                float back_align = back_n * (0.45f + 0.55f * back_v);
                float trans_vis = (ls.shadow_idx >= 0 && recv_shadows) ? mix(0.22f * ev.thin_gate, 1.0f, vis) : 1.0f;
                direct_sss += ev.beer_lambert * ev.lit_albedo * ev.sss_scatter_rgb
                    * (float3(1.0f) - F) * (coat_atten * back_align * ev.thin_gate * ev.sss_eff * kInvPi * 0.48f)
                    * (ls.illuminance * trans_vis);
            }
            if (ev.fuzz_grazing > 1e-5f) {
                float asperity_l = smoothstep(-0.25f, 0.55f, ndotl_macro);
                direct_sss += ev.fuzz_tint * (ev.fuzz_grazing * asperity_l * coat_atten * kInvPi) * lit_illum;
            }
        }
    }

    float3 direct_total = direct_diffuse + direct_specular + direct_sss;
    float3 indirect_total = ibl.diffuse + ibl.specular;
    float3 final_rgb = direct_total + indirect_total + ev.extra_radiance;

    uint debug_mode = frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth) {
        final_rgb = eval_linear_depth_vis(frame, world_pos);
    } else if (debug_mode != kDebugViewFinal) {
        final_rgb = apply_debug_view_mode(
            debug_mode, final_rgb, ev.lit_albedo, ev.world_micro_n, ev.aa_rough, 0.0f,
            combined_ao, direct_total, indirect_total, key_shadow_vis, direct_sss + ev.extra_radiance
        );
    }

    return float4(final_rgb, 1.0f);
}

// ============================================================================
// Class 7: RefractiveChamber Fragment Shader (Snell Chamber + Bilateral Iris + Sclera)
// ============================================================================

fragment float4 fs_forward_refractive_chamber(
    ForwardVSOut                              in            [[stage_in]],
    constant FrameUniforms&                   frame         [[buffer(R3D_FB_FRAME)]],
    constant PartUniforms&                    part          [[buffer(R3D_FB_PART)]],
    device const GpuLight*                    lights        [[buffer(R3D_FB_LIGHTS)]],
    device const GpuShadowCascade*            cascades      [[buffer(R3D_FB_SHADOWS)]],
    device const GpuRefractiveChamberMaterial* materials    [[buffer(R3D_FB_MATERIALS)]],
    device const uint*                        light_indices [[buffer(R3D_FB_LIGHT_INDICES)]],
    texturecube<float>                        ibl_cube      [[texture(R3D_FT_IBL_CUBE)]],
    texture2d<float>                          dfg_lut       [[texture(R3D_FT_DFG_LUT)]],
    depth2d_array<float>                      shadow_maps   [[texture(R3D_FT_SHADOW_MAPS)]],
    texture2d<float>                          screen_ao_tex [[texture(R3D_FT_SCREEN_AO)]],
    sampler                                   linear_clamp  [[sampler(R3D_FS_LINEAR_CLAMP)]],
    sampler                                   shadow_cmp    [[sampler(R3D_FS_SHADOW_CMP)]],
    bool                                      is_front_face [[front_facing]]
) {
    GpuRefractiveChamberMaterial mat = materials[part.material_index_flags.x];
    float3 world_pos = in.world_pos;
    float3x3 tbn = reconstruct_tbn(in, is_front_face);
    float3 base_n = tbn[2];
    float3 V = camera_view_dir_world(frame, world_pos);

    ChamberSurfaceEval ev = eval_refractive_chamber_surface(mat, world_pos, tbn, V, in.color0, in.uv0);
    float3 f0 = float3(compute_dielectric_f0(0.5f));

    ScreenAuxSample saux = sample_screen_aux(frame, screen_ao_tex, linear_clamp, in.position.xy, ev.N);
    float combined_ao = min(ev.mat_ao, saux.screen_ao);

    float2 dfg;
    float3 energy_comp;
    IblResult ibl = evaluate_ibl(
        frame, ibl_cube, dfg_lut, linear_clamp,
        ev.N, V, saux.diffuse_normal, ev.albedo, f0, 0.0f, ev.roughness,
        combined_ao, ev.clearcoat, ev.clearcoat_rough, dfg, energy_comp
    );

    float pre_exposure = frame.env_params.z;
    bool recv_shadows = (part.material_index_flags.w != 0u);
    int key_shadow_idx = (frame.key_light_dir_shadow.w >= -0.25f) ? int(frame.key_light_dir_shadow.w + 0.5f) : -1;

    float3 direct_total = float3(0.0f);
    float key_shadow_vis = 1.0f;
    uint light_count = get_active_light_count(frame, part);

    for (uint i = 0u; i < light_count; ++i) {
        uint lidx = get_active_light_index(part, light_indices, i);
        GpuLight light = lights[lidx];
        LightSample ls = evaluate_light(light, world_pos, pre_exposure);
        if (max(ls.illuminance.r, max(ls.illuminance.g, ls.illuminance.b)) <= 1e-6f) {
            continue;
        }
        float vis = 1.0f;
        if (recv_shadows && ls.shadow_idx >= 0) {
            vis = eval_shadow_vis_msl(
                frame, cascades, shadow_maps, linear_clamp, shadow_cmp,
                ls.shadow_idx, world_pos, base_n, ls.L,
                light.shadow_bias_normal_penumbra.z, in.position.xy
            );
            if (ls.shadow_idx == key_shadow_idx) {
                vis = min(vis, saux.contact_shadow);
                key_shadow_vis = vis;
            }
        }
        SurfaceShadingResult brdf = evaluate_direct_pbr(
            ev.N, V, ls.L, ev.albedo, f0, 0.0f, ev.roughness,
            energy_comp, ev.clearcoat, ev.clearcoat_rough, ls.illuminance * vis
        );
        direct_total += brdf.diffuse + brdf.specular;
    }

    float3 indirect_total = ibl.diffuse + ibl.specular;
    float3 final_rgb = direct_total + indirect_total;

    uint debug_mode = frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth) {
        final_rgb = eval_linear_depth_vis(frame, world_pos);
    } else if (debug_mode != kDebugViewFinal) {
        final_rgb = apply_debug_view_mode(
            debug_mode, final_rgb, ev.albedo, ev.N, ev.roughness, 0.0f,
            combined_ao, direct_total, indirect_total, key_shadow_vis, float3(0.0f)
        );
    }

    return float4(final_rgb, 1.0f);
}

// ============================================================================
// Class 8: MineralizedWetSurface Fragment Shader (Enamel/Dentine + Mucosa + Papillae)
// ============================================================================

fragment float4 fs_forward_mineralized_wet(
    ForwardVSOut                           in            [[stage_in]],
    constant FrameUniforms&                frame         [[buffer(R3D_FB_FRAME)]],
    constant PartUniforms&                 part          [[buffer(R3D_FB_PART)]],
    device const GpuLight*                 lights        [[buffer(R3D_FB_LIGHTS)]],
    device const GpuShadowCascade*         cascades      [[buffer(R3D_FB_SHADOWS)]],
    device const GpuMineralizedWetMaterial* materials    [[buffer(R3D_FB_MATERIALS)]],
    device const uint*                     light_indices [[buffer(R3D_FB_LIGHT_INDICES)]],
    texturecube<float>                     ibl_cube      [[texture(R3D_FT_IBL_CUBE)]],
    texture2d<float>                       dfg_lut       [[texture(R3D_FT_DFG_LUT)]],
    depth2d_array<float>                   shadow_maps   [[texture(R3D_FT_SHADOW_MAPS)]],
    texture2d<float>                       screen_ao_tex [[texture(R3D_FT_SCREEN_AO)]],
    sampler                                linear_clamp  [[sampler(R3D_FS_LINEAR_CLAMP)]],
    sampler                                shadow_cmp    [[sampler(R3D_FS_SHADOW_CMP)]],
    bool                                   is_front_face [[front_facing]]
) {
    GpuMineralizedWetMaterial mat = materials[part.material_index_flags.x];
    float3 world_pos = in.world_pos;
    float3x3 tbn = reconstruct_tbn(in, is_front_face);
    float3 base_n = tbn[2];
    float3 V = camera_view_dir_world(frame, world_pos);

    MineralizedWetEval ev = eval_mineralized_wet_surface(mat, world_pos, tbn, in.color0, in.uv0, in.uv1);
    ScreenAuxSample saux = sample_screen_aux(frame, screen_ao_tex, linear_clamp, in.position.xy, ev.N);
    float combined_ao = min(ev.mat_ao, saux.screen_ao);

    float2 dfg;
    float3 energy_comp;
    IblResult ibl = evaluate_ibl(
        frame, ibl_cube, dfg_lut, linear_clamp,
        ev.N, V, saux.diffuse_normal, ev.albedo, ev.f0, 0.0f, ev.roughness,
        combined_ao, ev.wet_coat, ev.wet_coat_rough, dfg, energy_comp
    );

    float pre_exposure = frame.env_params.z;
    bool recv_shadows = (part.material_index_flags.w != 0u);
    int key_shadow_idx = (frame.key_light_dir_shadow.w >= -0.25f) ? int(frame.key_light_dir_shadow.w + 0.5f) : -1;

    float3 direct_total = float3(0.0f);
    float3 direct_sss = float3(0.0f);
    float key_shadow_vis = 1.0f;
    uint light_count = get_active_light_count(frame, part);

    for (uint i = 0u; i < light_count; ++i) {
        uint lidx = get_active_light_index(part, light_indices, i);
        GpuLight light = lights[lidx];
        LightSample ls = evaluate_light(light, world_pos, pre_exposure);
        if (max(ls.illuminance.r, max(ls.illuminance.g, ls.illuminance.b)) <= 1e-6f) {
            continue;
        }
        float vis = 1.0f;
        if (recv_shadows && ls.shadow_idx >= 0) {
            vis = eval_shadow_vis_msl(
                frame, cascades, shadow_maps, linear_clamp, shadow_cmp,
                ls.shadow_idx, world_pos, base_n, ls.L,
                light.shadow_bias_normal_penumbra.z, in.position.xy
            );
            if (ls.shadow_idx == key_shadow_idx) {
                vis = min(vis, saux.contact_shadow);
                key_shadow_vis = vis;
            }
        }
        float3 lit_illum = ls.illuminance * vis;
        SurfaceShadingResult brdf = evaluate_direct_pbr(
            ev.N, V, ls.L, ev.albedo, ev.f0, 0.0f, ev.roughness,
            energy_comp, ev.wet_coat, ev.wet_coat_rough, lit_illum
        );
        direct_total += brdf.diffuse + brdf.specular;
        if (kSpecHasSubsurface) {
            direct_sss += evaluate_subsurface_lobe(ev.N, V, ls.L, ev.thickness, 10.5f, ev.subsurface_color, lit_illum);
        }
    }

    float3 indirect_total = ibl.diffuse + ibl.specular;
    float3 final_rgb = direct_total + direct_sss + indirect_total;

    uint debug_mode = frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth) {
        final_rgb = eval_linear_depth_vis(frame, world_pos);
    } else if (debug_mode != kDebugViewFinal) {
        final_rgb = apply_debug_view_mode(
            debug_mode, final_rgb, ev.albedo, ev.N, ev.roughness, 0.0f,
            combined_ao, direct_total, indirect_total, key_shadow_vis, direct_sss
        );
    }

    return float4(final_rgb, 1.0f);
}

// ============================================================================
// Additive Overdraw Counter & Skybox Shaders
// ============================================================================

fragment float4 fs_forward_overdraw(ForwardVSOut in [[stage_in]]) {
    (void)in;
    return float4(0.125f, 0.125f, 0.125f, 1.0f);
}

// ============================================================================
// Diagnostic Shading Modes: Clay, X-Ray, Portable Wireframe & Point Cloud
// ============================================================================

fragment float4 fs_forward_clay(
    ForwardVSOut                   in            [[stage_in]],
    constant FrameUniforms&        frame         [[buffer(R3D_FB_FRAME)]],
    constant PartUniforms&         part          [[buffer(R3D_FB_PART)]],
    device const GpuLight*         lights        [[buffer(R3D_FB_LIGHTS)]],
    device const GpuShadowCascade* cascades      [[buffer(R3D_FB_SHADOWS)]],
    device const uint*             light_indices [[buffer(R3D_FB_LIGHT_INDICES)]],
    texturecube<float>             ibl_cube      [[texture(R3D_FT_IBL_CUBE)]],
    texture2d<float>               dfg_lut       [[texture(R3D_FT_DFG_LUT)]],
    depth2d_array<float>           shadow_maps   [[texture(R3D_FT_SHADOW_MAPS)]],
    texture2d<float>               screen_ao_tex [[texture(R3D_FT_SCREEN_AO)]],
    sampler                        linear_clamp  [[sampler(R3D_FS_LINEAR_CLAMP)]],
    sampler                        shadow_cmp    [[sampler(R3D_FS_SHADOW_CMP)]],
    bool                           is_front_face [[front_facing]]
) {
    uint mat_class = part.material_index_flags.y;
    float3 N;
    float3 clay_albedo;
    if (mat_class == kMatClassFiber) {
        float cross_u = clamp(in.uv0.x, 0.0f, 1.0f) * 2.0f - 1.0f;
        if (abs(cross_u) > 0.92f) {
            r3d_discard();
        }
        float3 T_w = safe_norm3(in.aux0.xyz, float3(0.0f, -1.0f, 0.0f));
        float3 side_w = safe_norm3(in.world_bitangent, float3(1.0f, 0.0f, 0.0f));
        float3 base_n = safe_norm3(in.world_normal, float3(0.0f, 1.0f, 0.0f));
        float z_cyl = sqrt(max(1.0f - cross_u * cross_u, 0.0f));
        N = safe_norm3(side_w * cross_u + base_n * z_cyl, base_n);
        (void)T_w;
        clay_albedo = float3(0.28f, 0.26f, 0.24f);
    } else {
        float3x3 tbn = reconstruct_tbn(in, is_front_face);
        N = tbn[2];
        clay_albedo = (mat_class == kMatClassMineralizedWet)
            ? float3(0.45f, 0.43f, 0.40f)
            : float3(0.38f, 0.36f, 0.34f);
    }

    float3 V = camera_view_dir_world(frame, in.world_pos);
    float aa_rough = apply_specular_aa(0.50f, N);
    float3 f0 = float3(0.036f);

    ScreenAuxSample saux = sample_screen_aux(frame, screen_ao_tex, linear_clamp, in.position.xy, N);

    float2 dfg;
    float3 energy_comp;
    IblResult ibl = evaluate_ibl(
        frame, ibl_cube, dfg_lut, linear_clamp,
        N, V, saux.diffuse_normal, clay_albedo, f0, 0.0f, aa_rough,
        saux.screen_ao, 0.0f, 0.5f, dfg, energy_comp
    );

    float pre_exposure = frame.env_params.z;
    bool recv_shadows = (part.material_index_flags.w != 0u);
    int key_shadow_idx = (frame.key_light_dir_shadow.w >= -0.25f) ? int(frame.key_light_dir_shadow.w + 0.5f) : -1;

    float3 direct_total = float3(0.0f);
    uint light_count = get_active_light_count(frame, part);
    for (uint i = 0u; i < light_count; ++i) {
        uint lidx = get_active_light_index(part, light_indices, i);
        GpuLight light = lights[lidx];
        LightSample ls = evaluate_light(light, in.world_pos, pre_exposure);
        if (max(ls.illuminance.r, max(ls.illuminance.g, ls.illuminance.b)) <= 1e-6f) {
            continue;
        }
        float vis = 1.0f;
        if (recv_shadows && ls.shadow_idx >= 0) {
            vis = eval_shadow_vis_msl(
                frame, cascades, shadow_maps, linear_clamp, shadow_cmp,
                ls.shadow_idx, in.world_pos, N, ls.L,
                light.shadow_bias_normal_penumbra.z, in.position.xy
            );
            if (ls.shadow_idx == key_shadow_idx) {
                vis = min(vis, saux.contact_shadow);
            }
        }
        SurfaceShadingResult brdf = evaluate_direct_pbr(
            N, V, ls.L, clay_albedo, f0, 0.0f, aa_rough,
            energy_comp, 0.0f, 0.5f, ls.illuminance * vis
        );
        direct_total += brdf.diffuse + brdf.specular;
    }

    return float4(direct_total + ibl.diffuse + ibl.specular, 1.0f);
}

fragment float4 fs_forward_xray(
    ForwardVSOut            in            [[stage_in]],
    constant FrameUniforms& frame         [[buffer(R3D_FB_FRAME)]],
    constant PartUniforms&  part          [[buffer(R3D_FB_PART)]]
) {
    uint mat_class = part.material_index_flags.y;
    float3 N = safe_norm3(in.world_normal, float3(0.0f, 1.0f, 0.0f));
    float3 V = camera_view_dir_world(frame, in.world_pos);
    float ndotv = clamp(abs(dot(N, V)), 0.0f, 1.0f);
    float rim = pow(max(1.0f - ndotv, 0.0f), 2.15f);

    float3 rgb;
    if (mat_class == kMatClassMineralizedWet) {
        rgb = float3(1.00f, 0.78f, 0.40f) * (rim * 0.42f + 0.065f);
    } else if (mat_class == kMatClassRefractiveChamber) {
        rgb = float3(0.42f, 0.85f, 1.00f) * (rim * 0.34f + 0.045f);
    } else if (mat_class == kMatClassDielectricShell) {
        rgb = float3(0.30f, 0.68f, 0.90f) * (rim * 0.14f + 0.010f);
    } else if (mat_class == kMatClassFiber) {
        float cross_u = clamp(in.uv0.x, 0.0f, 1.0f) * 2.0f - 1.0f;
        float cov = clamp(1.0f - cross_u * cross_u, 0.0f, 1.0f);
        rgb = float3(0.45f, 0.42f, 0.40f) * (0.018f * cov);
    } else {
        rgb = float3(0.28f, 0.68f, 0.94f) * (rim * 0.22f + 0.020f);
    }
    return float4(rgb, 1.0f);
}

struct WireframeVSOut {
    float4 position [[position]];
    float3 world_pos;
    float3 world_normal;
    float3 bary;
};

vertex WireframeVSOut vs_forward_wireframe(
    device const GpuBaseVertex*               base_verts  [[buffer(R3D_VB_BASE)]],
    device const GpuAuxVertex*                aux_verts   [[buffer(R3D_VB_AUX)]],
    constant FrameUniforms&                   frame       [[buffer(R3D_VB_FRAME)]],
    constant PartUniforms&                    part        [[buffer(R3D_VB_PART)]],
    device const GpuComposableTissueMaterial* tissue_mats [[buffer(R3D_VB_TISSUE_MATERIALS)]],
    device const uint*                        index_words [[buffer(R3D_VB_PREV_BASE)]],
    uint                                      vid         [[vertex_id]]
) {
    uint vi;
    if ((part.light_slice_and_ids.w & kPartFlagIndexU16) != 0u) {
        uint word = index_words[vid >> 1u];
        vi = ((vid & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
    } else {
        vi = index_words[vid];
    }

    GpuBaseVertex v = base_verts[vi];
    float3 world_pos = (part.world_mat * float4(v.pos_pad.xyz, 1.0f)).xyz;
    float3 world_n = safe_norm3((part.normal_mat * float4(v.normal_pad.xyz, 0.0f)).xyz, float3(0.0f, 1.0f, 0.0f));

    if (part.material_index_flags.z != 0u && kSpecHasVertexDisplacement) {
        GpuAuxVertex a = aux_verts[vi];
        float disp_m = 0.0f;
        R3D_EVAL_TISSUE_VERTEX_DISPLACEMENT(
            tissue_mats[part.material_index_flags.x], a.attr0, v.color0, v.uv1, disp_m
        );
        if (disp_m > 1e-6f) {
            world_pos += world_n * disp_m;
        }
    }

    uint corner = vid % 3u;
    WireframeVSOut out;
    out.position = frame.view_proj * float4(world_pos, 1.0f);
    out.world_pos = world_pos;
    out.world_normal = world_n;
    out.bary = (corner == 0u) ? float3(1.0f, 0.0f, 0.0f)
             : ((corner == 1u) ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f));
    return out;
}

fragment float4 fs_forward_wireframe(
    WireframeVSOut          in            [[stage_in]],
    constant FrameUniforms& frame         [[buffer(R3D_FB_FRAME)]],
    constant PartUniforms&  part          [[buffer(R3D_FB_PART)]],
    bool                    is_front_face [[front_facing]]
) {
    float3 N = safe_norm3(in.world_normal, float3(0.0f, 1.0f, 0.0f));
    if (!is_front_face) {
        N = -N;
    }
    float3 V = camera_view_dir_world(frame, in.world_pos);
    float hemi = clamp(dot(N, safe_norm3(V + float3(0.25f, 0.45f, 0.25f), V)) * 0.5f + 0.5f, 0.0f, 1.0f);
    float3 fill_rgb = mix(float3(0.030f, 0.036f, 0.046f), float3(0.085f, 0.098f, 0.118f), hemi);

    uint mat_class = part.material_index_flags.y;
    float3 line_rgb = float3(0.68f, 0.84f, 0.98f);
    if (mat_class == kMatClassMineralizedWet) {
        line_rgb = float3(0.96f, 0.86f, 0.54f);
    } else if (mat_class == kMatClassRefractiveChamber) {
        line_rgb = float3(0.46f, 0.90f, 0.98f);
    } else if (mat_class == kMatClassFiber) {
        line_rgb = float3(0.76f, 0.68f, 0.54f);
    }

    float3 d = max(r3d_fwidth(in.bary), float3(1e-5f));
    float3 a3 = smoothstep(float3(0.0f), d * 1.25f, in.bary);
    float edge = 1.0f - min(a3.x, min(a3.y, a3.z));

    return float4(mix(fill_rgb, line_rgb, edge), 1.0f);
}

fragment float4 fs_forward_pointcloud_depth(
    ForwardVSOut            in            [[stage_in]],
    constant FrameUniforms& frame         [[buffer(R3D_FB_FRAME)]],
    bool                    is_front_face [[front_facing]]
) {
    float3 N = safe_norm3(in.world_normal, float3(0.0f, 1.0f, 0.0f));
    if (!is_front_face) {
        N = -N;
    }
    float3 V = camera_view_dir_world(frame, in.world_pos);
    float rim = pow(clamp(1.0f - abs(dot(N, V)), 0.0f, 1.0f), 2.5f);
    float3 base = float3(0.026f, 0.030f, 0.038f) + float3(0.035f, 0.050f, 0.068f) * rim;
    return float4(base, 1.0f);
}

struct PointCloudVSOut {
    float4 position [[position]];
    float2 local_xy;
    float3 color_rgb;
};

vertex PointCloudVSOut vs_forward_points(
    device const GpuBaseVertex*               base_verts  [[buffer(R3D_VB_BASE)]],
    device const GpuAuxVertex*                aux_verts   [[buffer(R3D_VB_AUX)]],
    constant FrameUniforms&                   frame       [[buffer(R3D_VB_FRAME)]],
    constant PartUniforms&                    part        [[buffer(R3D_VB_PART)]],
    device const GpuComposableTissueMaterial* tissue_mats [[buffer(R3D_VB_TISSUE_MATERIALS)]],
    uint                                      vid         [[vertex_id]]
) {
    uint mat_class = part.material_index_flags.y;
    uint stride = (mat_class == kMatClassFiber) ? 2u : 1u;
    uint pt_idx = (vid / 6u) * stride;
    uint corner = vid % 6u;

    GpuBaseVertex v = base_verts[pt_idx];
    float3 world_pos = (part.world_mat * float4(v.pos_pad.xyz, 1.0f)).xyz;
    float3 world_n = safe_norm3((part.normal_mat * float4(v.normal_pad.xyz, 0.0f)).xyz, float3(0.0f, 1.0f, 0.0f));

    if (part.material_index_flags.z != 0u && kSpecHasVertexDisplacement) {
        GpuAuxVertex a = aux_verts[pt_idx];
        float disp_m = 0.0f;
        R3D_EVAL_TISSUE_VERTEX_DISPLACEMENT(
            tissue_mats[part.material_index_flags.x], a.attr0, v.color0, v.uv1, disp_m
        );
        if (disp_m > 1e-6f) {
            world_pos += world_n * disp_m;
        }
    }

    float4 clip = frame.view_proj * float4(world_pos, 1.0f);
    float2 q;
    if (corner == 0u)      { q = float2(-1.0f, -1.0f); }
    else if (corner == 1u) { q = float2( 1.0f, -1.0f); }
    else if (corner == 2u) { q = float2( 1.0f,  1.0f); }
    else if (corner == 3u) { q = float2(-1.0f, -1.0f); }
    else if (corner == 4u) { q = float2( 1.0f,  1.0f); }
    else                   { q = float2(-1.0f,  1.0f); }

    float radius_px = (mat_class == kMatClassFiber) ? 1.15f : 1.65f;
    float2 ndc_off = q * (radius_px * 2.0f) * frame.viewport_size_inv.zw;
    clip.xy += ndc_off * clip.w;
    clip.z = min(clip.z + 0.00035f * clip.w, clip.w);

    float3 V = camera_view_dir_world(frame, world_pos);
    float facing = clamp(abs(dot(world_n, V)) * 0.55f + 0.45f, 0.35f, 1.0f);
    float3 col = float3(0.48f, 0.86f, 1.00f);
    if (mat_class == kMatClassMineralizedWet) {
        col = float3(1.00f, 0.84f, 0.46f);
    } else if (mat_class == kMatClassRefractiveChamber) {
        col = float3(0.54f, 0.96f, 0.72f);
    } else if (mat_class == kMatClassFiber) {
        col = float3(0.88f, 0.72f, 0.52f);
    }

    PointCloudVSOut out;
    out.position = clip;
    out.local_xy = q;
    out.color_rgb = col * facing;
    return out;
}

fragment float4 fs_forward_points(PointCloudVSOut in [[stage_in]]) {
    float r = length(in.local_xy);
    if (r > 1.0f) {
        r3d_discard();
    }
    float aa = 1.0f - smoothstep(0.65f, 1.0f, r);
    return float4(in.color_rgb * aa, 1.0f);
}

fragment float4 fs_skin_mask(ForwardVSOut in [[stage_in]]) {
    (void)in;
    return float4(1.0f, 1.0f, 1.0f, 1.0f);
}

struct SkyboxVSOut {
    float4 position [[position]];
    float2 ndc_xy;
};

vertex SkyboxVSOut vs_skybox(uint vid [[vertex_id]]) {
    float2 pos = float2(float((vid & 1u) << 2u) - 1.0f, float((vid & 2u) << 1u) - 1.0f);
    SkyboxVSOut out;
    out.position = float4(pos, 0.0f, 1.0f);
    out.ndc_xy = pos;
    return out;
}

fragment float4 fs_skybox(
    SkyboxVSOut             in           [[stage_in]],
    constant FrameUniforms& frame        [[buffer(R3D_FB_FRAME)]],
    texturecube<float>      ibl_cube     [[texture(R3D_FT_IBL_CUBE)]],
    sampler                 linear_clamp [[sampler(R3D_FS_LINEAR_CLAMP)]]
) {
    uint debug_mode = frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth
        || debug_mode == kDebugViewOverdraw
        || debug_mode == kDebugViewScreenVelocity
        || debug_mode == kDebugViewSsrConfidence) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    float3 solid_rgb = frame.skybox_color.rgb;
    float cube_blend = clamp(frame.skybox_color.w, 0.0f, 1.0f);

    float3 out_rgb = solid_rgb;
    if (cube_blend > 1e-4f) {
        float4 near_w = frame.inv_view_proj * float4(in.ndc_xy, 1.0f, 1.0f);
        float4 far_w  = frame.inv_view_proj * float4(in.ndc_xy, 0.001f, 1.0f);
        float3 p0 = near_w.xyz / max(abs(near_w.w), 1e-6f) * (near_w.w < 0.0f ? -1.0f : 1.0f);
        float3 p1 = far_w.xyz  / max(abs(far_w.w), 1e-6f)  * (far_w.w  < 0.0f ? -1.0f : 1.0f);
        float3 ray_dir = safe_norm3(p1 - p0, float3(0.0f, 0.0f, -1.0f));
        float3 env_dir = rotate_y(ray_dir, -frame.env_params.y);
        float ibl_scale = frame.env_params.x * frame.env_params.z;
        float3 env_rgb = ibl_cube.sample(linear_clamp, env_dir, level(0.0f)).rgb * ibl_scale;
        out_rgb = mix(solid_rgb, env_rgb, cube_blend);
    }

    return float4(out_rgb, 1.0f);
}
