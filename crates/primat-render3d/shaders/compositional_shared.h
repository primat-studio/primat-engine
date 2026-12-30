// PRI'MAT Engine — Single-Source Species-Agnostic Compositional Biophysical Shaders
// Implements:
//   - Class 6: ComposableTissue (Beer-Lambert chromophores, 20-segment 3D tubular relief network,
//              micro-relief, landmarks, fibrotic scar, ungual keratin plate, Burley SSS + thin-slab transmission)
//   - Class 7: RefractiveChamber (Snell anterior chamber ray refraction, bilateral heterochromia,
//              4-stop stromal pigment ramp, radial trabeculae/crypts/collarette, caustics, margin occlusion)
//   - Class 8: MineralizedWetSurface (enamel/dentine/perikymata/embrasure/selection, stippled mucosa,
//              pooled liquid meniscus, dual-scale Voronoi papillae, warm cavity aperture attenuation)
// Shared 1:1 between Metal 3.1 and Vulkan 1.4 with compile-time specialization constants.

#ifndef PRIMAT_RENDER3D_COMPOSITIONAL_SHARED_H
#define PRIMAT_RENDER3D_COMPOSITIONAL_SHARED_H

#include "surface_models_shared.h"
#include "brdf_shared.h"

// ============================================================================
// Parametric 3D Distance & Tubular Profile Primitives (CPU-Precomputed Invariants)
// ============================================================================

R3D_INLINE float seg_dist3(float3 p, float3 a, float3 b) {
    float3 ab = b - a;
    float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-8f), 0.0f, 1.0f);
    return length(p - (a + ab * t));
}

R3D_INLINE float seg_dist3_precomp(float3 p, float3 p0, float3 ab, float inv_len_sq) {
    float t = clamp(dot(p - p0, ab) * inv_len_sq, 0.0f, 1.0f);
    return length(p - (p0 + ab * t));
}

R3D_INLINE float tube_profile(float d, float radius) {
    float u = clamp(d / max(radius, 1e-5f), 0.0f, 1.0f);
    float om = 1.0f - u * u;
    return om * sqrt(max(om, 0.0f));
}

R3D_INLINE float cyl_vein_dist_precomp(
    float3 p,
    float3 axis_a,
    float3 ab,
    float  inv_len_sq,
    float  ab_len,
    float3 dir_a,
    float3 dir_b,
    float  max_r
) {
    if (inv_len_sq <= 0.0f || ab_len <= 1e-6f) {
        return 1.0f;
    }
    float t_raw = dot(p - axis_a, ab) * inv_len_sq;
    if (t_raw < -0.14f || t_raw > 1.14f) {
        return 1.0f;
    }
    float3 ab_u = ab / ab_len;
    float t = clamp(t_raw, 0.0f, 1.0f);
    float3 rad = p - (axis_a + ab * t);
    float3 rad_p = rad - ab_u * dot(rad, ab_u);
    float r_len = length(rad_p);
    if (r_len < 0.011f || r_len > max_r) {
        return 1.0f;
    }
    float3 u_rad = rad_p / r_len;
    float3 td = mix(dir_a, dir_b, t);
    float3 td_p = td - ab_u * dot(td, ab_u);
    float td_l2 = dot(td_p, td_p);
    float3 td_u = (td_l2 > 1e-10f) ? (td_p * r3d_rsqrt(td_l2)) : u_rad;
    float arc_d = r_len * length(u_rad - td_u);
    float end_d = max(0.0f, max(-t_raw, t_raw - 1.0f)) * ab_len;
    return sqrt(arc_d * arc_d + end_d * end_d);
}

R3D_INLINE void eval_tubular_segment_step(
    GpuTubularSegment seg,
    float3            p_ref,
    float             ax,
    float3            q_vein,
    float3            p_sym,
    float3            tort,
    float             r_trunk,
    float             trunk_str,
    float             branch_str,
    float             tendon_def,
    float             palmoplantar_mask,
    float             live_strain,
    R3D_INOUT(float,  major_trunks),
    R3D_INOUT(float,  tendon_3d),
    R3D_INOUT(bool,   has_vein_seg)
) {
    uint kind = uint(seg.p0_kind.w + 0.5f);
    float3 p0 = seg.p0_kind.xyz;
    float  ab_len = seg.p1_len.w;
    float3 ab = seg.ab_inv_len_sq.xyz;
    float  inv_len_sq = seg.ab_inv_len_sq.w;
    float3 dir0 = seg.dir0_pad.xyz;
    float3 dir1 = seg.dir1_pad.xyz;
    float4 rw = seg.radii_weights;
    float4 abounds = seg.axial_bounds;

    if (kind == kTubularKindCylindricalVein) {
        has_vein_seg = true;
        if (trunk_str > 0.005f) {
            float d = cyl_vein_dist_precomp(q_vein, p0, ab, inv_len_sq, ab_len, dir0, dir1, rw.y);
            float prof = tube_profile(d, r_trunk * rw.x);
            float gate = clamp(abounds.x + abounds.y * branch_str + abs(live_strain) * abounds.z, 0.0f, abounds.w);
            float pad_atten = 1.0f - palmoplantar_mask * rw.w;
            major_trunks = max(major_trunks, prof * gate * rw.z * pad_atten);
        }
    } else if (kind == kTubularKindPlanarArchVein) {
        has_vein_seg = true;
        if (trunk_str > 0.005f) {
            float lat_gate = ((abounds.y > abounds.x) ? smoothstep(abounds.x, abounds.y, ax) : 1.0f)
                * (1.0f - palmoplantar_mask * rw.w);
            if (lat_gate > 0.01f) {
                float3 rel = q_vein - p0;
                float side = dot(rel, dir0);
                if (side > rw.y) {
                    float3 p_proj = p0 + (rel - dir0 * side);
                    float dv = seg_dist3_precomp(p_proj, p0, ab, inv_len_sq);
                    if (dot(dir1, dir1) > 1e-8f) {
                        dv = min(dv, seg_dist3(p_proj, p0, dir1));
                    }
                    major_trunks = max(major_trunks, tube_profile(dv, r_trunk * rw.x) * lat_gate * rw.z);
                }
            }
        }
    } else if (kind == kTubularKindGaussianSpotVein) {
        has_vein_seg = true;
        if (trunk_str > 0.005f) {
            float zone = smoothstep(dir0.x, dir0.y, ax)
                * smoothstep(abounds.x, abounds.y, p_ref.y)
                * (1.0f - smoothstep(abounds.z, abounds.w, p_ref.y))
                * smoothstep(dir0.z, dir1.x, p_ref.z)
                * (1.0f - palmoplantar_mask * rw.w);
            if (zone > 0.005f) {
                float d_spot = abs((p_ref.z - p0.z) - (p_ref.y - p0.y) * dir1.y + tort.z * dir1.z);
                major_trunks = max(major_trunks, tube_profile(d_spot, r_trunk * rw.x) * zone * rw.z);
            }
        }
    } else if (kind == kTubularKindLinearTendon) {
        if (tendon_def > 0.02f) {
            float lat_gate = ((abounds.y > abounds.x) ? smoothstep(abounds.x, abounds.y, ax) : 1.0f)
                * (1.0f - palmoplantar_mask * abounds.w);
            if (lat_gate > 0.01f) {
                float stretch_boost = 1.0f + clamp(live_strain, 0.0f, abounds.z) * rw.w;
                if (dot(dir0, dir0) > 1e-8f) {
                    float3 rel = p_sym - p0;
                    float side = dot(rel, dir0);
                    if (side > rw.y) {
                        float3 p_proj = p0 + (rel - dir0 * side);
                        float dt = seg_dist3_precomp(p_proj, p0, ab, inv_len_sq);
                        if (dot(dir1, dir1) > 1e-8f) {
                            dt = min(dt, seg_dist3(p_proj, p0, dir1));
                        }
                        tendon_3d = max(tendon_3d, tube_profile(dt, rw.x) * lat_gate * stretch_boost * rw.z);
                    }
                } else {
                    float dt = seg_dist3_precomp(p_sym, p0, ab, inv_len_sq);
                    tendon_3d = max(tendon_3d, tube_profile(dt, rw.x) * lat_gate * stretch_boost * rw.z);
                }
            }
        }
    } else if (kind == kTubularKindAchillesTendon) {
        if (tendon_def > 0.02f) {
            if (p_ref.y > abounds.x && p_ref.y < abounds.y && p_ref.z < abounds.z) {
                float d_ach = cyl_vein_dist_precomp(p_sym, p0, ab, inv_len_sq, ab_len, dir0, dir1, rw.y);
                float stretch_boost = 1.0f + clamp(live_strain, 0.0f, abounds.w) * rw.w;
                tendon_3d = max(tendon_3d, tube_profile(d_ach, rw.x) * stretch_boost * rw.z);
            }
        }
    } else if (kind == kTubularKindCervicalTendon) {
        if (tendon_def > 0.02f) {
            if (p_ref.y > abounds.x && p_ref.y < abounds.y && p_ref.z > abounds.z) {
                float d_scm = cyl_vein_dist_precomp(p_sym, p0, ab, inv_len_sq, ab_len, dir0, dir1, rw.y);
                float scm_strain = abounds.w + clamp(abs(live_strain) * rw.w, 0.0f, 0.78f);
                tendon_3d = max(tendon_3d, tube_profile(d_scm, rw.x) * scm_strain * rw.z);
            }
        }
    } else if (kind == kTubularKindClavicleRidge) {
        if (tendon_def > 0.02f) {
            if (p_ref.y > abounds.x && p_ref.y < abounds.y && p_ref.z > abounds.z) {
                float d_clav = seg_dist3_precomp(p_sym, p0, ab, inv_len_sq);
                tendon_3d = max(tendon_3d, tube_profile(d_clav, rw.x) * rw.z);
            }
        }
    }
}

R3D_INLINE float eval_dendritic_tributaries(
    float3 p_ref,
    float  ax,
    float  lr_phase,
    float3 tort,
    float  trunk_str,
    float  branch_str
) {
    float distal_limb_mask = max(
        smoothstep(0.32f, 0.40f, ax) * smoothstep(0.14f, 0.42f, p_ref.y),
        (1.0f - smoothstep(-0.36f, -0.26f, p_ref.y)) * smoothstep(-0.81f, -0.74f, p_ref.y)
    );
    float chest_clav_mask = smoothstep(0.025f, 0.19f, ax) * smoothstep(0.41f, 0.58f, p_ref.y)
        * (1.0f - smoothstep(0.59f, 0.64f, p_ref.y)) * smoothstep(0.06f, 0.13f, p_ref.z);
    float muscle_belly_mask = max(
        smoothstep(0.16f, 0.24f, ax) * smoothstep(0.34f, 0.58f, p_ref.y),
        max(
            chest_clav_mask,
            (1.0f - smoothstep(-0.02f, 0.05f, p_ref.y)) * smoothstep(-0.68f, -0.58f, p_ref.y)
        )
    );

    float branch_drive = distal_limb_mask * clamp(trunk_str * 0.62f, 0.0f, 0.95f)
        + chest_clav_mask * clamp(trunk_str * 0.42f + branch_str * 0.45f, 0.0f, 0.92f)
        + muscle_belly_mask * clamp(branch_str * 0.82f, 0.0f, 1.05f);

    if (branch_drive <= 0.015f) {
        return 0.0f;
    }

    float3 cw1 = p_ref * float3(34.0f, 22.0f, 34.0f) + tort * 240.0f;
    float r_c1 = abs(noise3d(cw1) - 0.5f);
    float ridge1 = (1.0f - smoothstep(0.005f, 0.044f, r_c1))
        * smoothstep(0.34f, 0.64f, noise3d(p_ref * 16.0f + float3(lr_phase, 4.1f, 8.3f)));

    float3 cw2 = p_ref * float3(68.0f, 44.0f, 68.0f) + tort * 360.0f;
    float r_c2 = abs(noise3d(cw2) - 0.5f);
    float ridge2 = (1.0f - smoothstep(0.004f, 0.034f, r_c2))
        * smoothstep(0.40f, 0.68f, noise3d(p_ref * 31.0f + float3(6.2f, lr_phase, 2.7f)));

    return (ridge1 * 0.82f + ridge2 * 0.46f) * clamp(branch_drive, 0.0f, 1.10f);
}

// Zero-copy macro evaluating the 20-segment tubular network directly from SSBO/device memory
// (never loads inactive segments beyond `active_segment_count`).
#define R3D_EVAL_TUBULAR_NETWORK(mat_expr, p_ref, bilateral_sym, palmo_mask, nail_mask, lip_mask, live_strain, out_vt) \
    do {                                                                                                               \
        (out_vt) = float3(0.0f);                                                                                       \
        float _sgate = (1.0f - (nail_mask)) * (1.0f - (lip_mask)) * (1.0f - (palmo_mask) * 0.94f);                     \
        float4 _tparams = (mat_expr).tubular_params;                                                                   \
        float2 _tmeta = (mat_expr).tubular_meta.xy;                                                                    \
        uint _seg_cnt = min(uint(_tmeta.y + 0.5f), 20u);                                                               \
        if (_sgate > 0.01f && _seg_cnt > 0u && (_tparams.x > 0.005f || _tmeta.x > 0.02f)) {                            \
            float _ax = (bilateral_sym) ? abs((p_ref).x) : (p_ref).x;                                                  \
            float _lr = ((bilateral_sym) && (p_ref).x < 0.0f) ? 3.71f : 0.0f;                                          \
            float _tamp = 0.0026f + 0.0052f * _tparams.w;                                                              \
            float3 _tort = float3(                                                                                     \
                noise3d((p_ref) * 30.0f + float3(_lr, 1.7f, 4.3f)) - 0.5f,                                             \
                noise3d((p_ref) * 30.0f + float3(5.2f, _lr, 2.9f)) - 0.5f,                                             \
                noise3d((p_ref) * 30.0f + float3(2.4f, 7.1f, _lr)) - 0.5f                                              \
            ) * _tamp;                                                                                                 \
            float3 _q_vein = float3(_ax, (p_ref).y, (p_ref).z) + _tort;                                                \
            float3 _p_sym = float3(_ax, (p_ref).y, (p_ref).z);                                                         \
            float _r_trunk = 0.0028f + 0.0021f * clamp(_tparams.w, 0.25f, 1.48f);                                      \
            float _maj = 0.0f;                                                                                         \
            float _tend = 0.0f;                                                                                        \
            bool _has_v = false;                                                                                       \
            for (uint _si = 0u; _si < _seg_cnt; ++_si) {                                                               \
                GpuTubularSegment _seg = (mat_expr).segments[_si];                                                     \
                eval_tubular_segment_step(                                                                             \
                    _seg, (p_ref), _ax, _q_vein, _p_sym, _tort, _r_trunk,                                              \
                    _tparams.x, _tparams.z, _tmeta.x, (palmo_mask), (live_strain),                                     \
                    _maj, _tend, _has_v                                                                                \
                );                                                                                                     \
            }                                                                                                          \
            float _vein_opt = 0.0f;                                                                                    \
            float _vein_3d = 0.0f;                                                                                     \
            if (_tparams.x > 0.005f && _has_v) {                                                                       \
                float _hydro = (1.0f + 0.22f * clamp((0.40f - (p_ref).y) * 0.75f, -0.15f, 0.45f))                      \
                    * (1.0f + 0.36f * clamp(abs(live_strain) * 2.1f, 0.0f, 0.52f));                                    \
                float _collat = eval_dendritic_tributaries((p_ref), _ax, _lr, _tort, _tparams.x, _tparams.z);          \
                float _tgain = clamp(_tparams.x, 0.0f, 1.65f);                                                         \
                _vein_3d  = clamp(max(_maj * min(_tgain, 1.15f), _collat * 0.78f) * _hydro, 0.0f, 1.0f) * _sgate;      \
                _vein_opt = clamp(max(_maj * _tgain, _collat * 0.95f) * _hydro, 0.0f, 1.0f) * _sgate;                  \
            }                                                                                                          \
            float _tend_out = clamp(_tend, 0.0f, 1.0f) * _sgate;                                                       \
            (out_vt) = float3(_vein_opt, _vein_3d, _tend_out);                                                         \
        }                                                                                                              \
    } while (false)

R3D_INLINE float eval_localized_spot_vertex_disp(GpuLocalizedTissueSpot sp, float3 raw_ref) {
    float r = sp.pos_radius.w;
    float elev = sp.pigment_elev.z;
    if (r <= 1e-5f || elev <= 1e-5f) {
        return 0.0f;
    }
    float3 d = raw_ref - sp.pos_radius.xyz;
    float r_max = r * max(sp.normal_aspect.w, 1.0f) * 1.45f;
    float d2 = dot(d, d);
    if (d2 >= r_max * r_max) {
        return 0.0f;
    }
    float ang = sp.shape_sel.x;
    float ca = cos(ang);
    float sa = sin(ang);
    float2 rot_xy = float2(d.x * ca - d.y * sa, d.x * sa + d.y * ca);
    float3 d_aniso = float3(rot_xy.x, rot_xy.y * sp.normal_aspect.w, d.z);
    float rn = length(d_aniso) / r;
    float dome = clamp(1.0f - rn * rn, 0.0f, 1.0f);
    return elev * dome * dome;
}

R3D_INLINE void eval_localized_spot_fragment_step(
    GpuLocalizedTissueSpot sp,
    float3                 raw_ref,
    float3                 smooth_n,
    R3D_INOUT(float3, io_albedo_mul),
    R3D_INOUT(float,  io_spot_bump),
    R3D_INOUT(float,  io_spot_rough_delta),
    R3D_INOUT(float3, io_extra_rad)
) {
    float r = sp.pos_radius.w;
    if (r <= 1e-5f) {
        return;
    }
    float3 d = raw_ref - sp.pos_radius.xyz;
    float r_max = r * max(sp.normal_aspect.w, 1.0f) * 1.85f;
    if (dot(d, d) > r_max * r_max) {
        return;
    }
    float n_gate = 1.0f;
    float n_len2 = dot(sp.normal_aspect.xyz, sp.normal_aspect.xyz);
    if (n_len2 > 0.25f) {
        n_gate = smoothstep(0.05f, 0.35f, dot(smooth_n, sp.normal_aspect.xyz));
        if (n_gate <= 1e-4f) {
            return;
        }
    }
    float ang = sp.shape_sel.x;
    float ca = cos(ang);
    float sa = sin(ang);
    float2 rot_xy = float2(d.x * ca - d.y * sa, d.x * sa + d.y * ca);
    float3 d_aniso = float3(rot_xy.x, rot_xy.y * sp.normal_aspect.w, d.z);
    float irreg_n = (noise3d(raw_ref * (1.8f / max(r, 0.0006f)) + float3(sp.shape_sel.w * 13.7f, sp.shape_sel.w * 7.3f, 2.1f)) - 0.5f) * 2.0f;
    float r_norm = (length(d_aniso) / r) + irreg_n * (sp.shape_sel.y * 0.26f);

    float soft = clamp(sp.pigment_elev.w, 0.08f, 0.95f);
    float mask = (1.0f - smoothstep(max(1.0f - soft, 0.05f), 1.0f + soft * 0.35f, r_norm)) * n_gate;
    if (mask > 1e-4f) {
        float dens = sp.pigment_elev.x;
        float warm = sp.pigment_elev.y;
        float3 nevus_ext = mix(float3(1.15f, 1.65f, 2.22f), float3(0.84f, 1.56f, 2.38f), warm);
        float3 atten = exp(-nevus_ext * (dens * 2.55f * mask));
        io_albedo_mul *= atten;

        float elev = sp.pigment_elev.z;
        if (elev > 1e-5f) {
            float dome = clamp(1.0f - r_norm * r_norm, 0.0f, 1.0f) * n_gate;
            io_spot_bump += dome * dome * (elev * 1350.0f);
            io_spot_rough_delta -= dome * 0.08f;
        } else {
            io_spot_rough_delta += mask * 0.03f;
        }
    }

    float sel = sp.shape_sel.z;
    if (sel > 0.01f) {
        float ring = exp(-pow((r_norm - 1.38f) / 0.16f, 2.0f)) * n_gate * sel;
        io_extra_rad += float3(1.0f, 0.68f, 0.18f) * (ring * 0.65f);
    }
}

R3D_INLINE void eval_tissue_region_highlight(
    GpuTissueRegionHighlight rh,
    float3                   raw_ref,
    R3D_INOUT(float3, io_albedo),
    R3D_INOUT(float3, io_extra_rad)
) {
    if (rh.center_active.w < 0.5f || rh.color_alpha.w <= 1e-3f) {
        return;
    }
    float3 q0 = (raw_ref - rh.center_active.xyz) * rh.inv_extents_mirror.xyz;
    float d2 = dot(q0, q0);
    if (rh.inv_extents_mirror.w > 0.5f) {
        float3 c_mir = float3(-rh.center_active.x, rh.center_active.y, rh.center_active.z);
        float3 q1 = (raw_ref - c_mir) * rh.inv_extents_mirror.xyz;
        d2 = min(d2, dot(q1, q1));
    }
    if (d2 > 2.25f) {
        return;
    }
    float r_ell = sqrt(d2);
    float a = rh.color_alpha.w;
    float fill = (1.0f - smoothstep(0.66f, 1.04f, r_ell)) * a;
    float rim = exp(-pow((r_ell - 0.94f) / 0.10f, 2.0f)) * a;
    io_albedo = mix(io_albedo, rh.color_alpha.xyz, fill * 0.45f);
    io_extra_rad += rh.color_alpha.xyz * (fill * 0.14f + rim * 0.48f);
}

#define R3D_EVAL_TISSUE_VERTEX_DISPLACEMENT(mat_expr, meta, color0_v, uv1_v, out_disp_m)                               \
    do {                                                                                                               \
        (out_disp_m) = 0.0f;                                                                                           \
        float _relief_m = (mat_expr).tubular_params.y;                                                                 \
        float _tend_def = (mat_expr).tubular_meta.x;                                                                   \
        if ((meta).w > 0.5f && (_relief_m > 0.00002f || _tend_def > 0.02f)) {                                          \
            float4 _rorig = (mat_expr).ref_origin_inv_scale;                                                           \
            float4 _rband = (mat_expr).ref_band_and_flags;                                                             \
            float3 _p_ref = ((meta).xyz - _rorig.xyz) * _rorig.w;                                                      \
            float _lstrain = ((meta).w > 1.05f) ? clamp((meta).w - 1.5f, -0.65f, 0.65f) : 0.0f;                        \
            float _is_head = smoothstep(_rband.x, _rband.y, _p_ref.y);                                                 \
            float _is_body = 1.0f - _is_head;                                                                          \
            float _lip_m = (color0_v).g * _is_head;                                                                    \
            bool _kplate_en = ((mat_expr).wrinkles_and_keratin.w > 0.5f);                                              \
            float _nfield = _kplate_en ? (clamp(-(uv1_v).x, 0.0f, 1.0f) * _is_body) : 0.0f;                            \
            float _nplate = smoothstep(0.44f, 0.54f, _nfield);                                                         \
            float _palmo = max((uv1_v).y, 0.0f) * _is_body * (1.0f - _nplate);                                         \
            float3 _vt;                                                                                                \
            R3D_EVAL_TUBULAR_NETWORK((mat_expr), _p_ref, (_rband.z > 0.5f), _palmo, _nplate, _lip_m, _lstrain, _vt);   \
            float _stylize = (mat_expr).canopy_and_stylize.z;                                                          \
            (out_disp_m) = (_vt.y * _relief_m + _vt.z * (0.00072f * _tend_def)) * (1.0f - _stylize * 0.78f);           \
        }                                                                                                              \
        if ((meta).w > 0.5f) {                                                                                         \
            uint _sp_cnt = min(uint((mat_expr).spot_meta.x + 0.5f), 32u);                                              \
            for (uint _li = 0u; _li < _sp_cnt; ++_li) {                                                                \
                (out_disp_m) += eval_localized_spot_vertex_disp((mat_expr).localized_spots[_li], (meta).xyz);          \
            }                                                                                                          \
        }                                                                                                              \
    } while (false)

// ============================================================================
// Fine Subdermal Venous Web, Cranial Zones, Micro-Relief & Precomputed Scar
// ============================================================================

R3D_INLINE float eval_fine_subdermal_venous_web(
    float3 p_ref,
    float  ax,
    float  is_head,
    float  palmoplantar_mask,
    float  nail_mask,
    float  lip_mask,
    float  strength
) {
    if (strength <= 0.01f) {
        return 0.0f;
    }
    float region_w = 0.0f;
    if (is_head > 0.5f) {
        float temple = smoothstep(0.044f, 0.066f, ax)
            * smoothstep(0.765f, 0.792f, p_ref.y)
            * (1.0f - smoothstep(0.842f, 0.868f, p_ref.y))
            * smoothstep(0.040f, 0.105f, p_ref.z);
        float eyelid_thin = (1.0f - smoothstep(0.014f, 0.048f, ax))
            * smoothstep(0.798f, 0.810f, p_ref.y)
            * (1.0f - smoothstep(0.828f, 0.838f, p_ref.y))
            * smoothstep(0.120f, 0.142f, p_ref.z);
        region_w = max(temple * 0.85f, eyelid_thin * 0.45f);
    } else {
        float inner_wrist = smoothstep(0.42f, 0.49f, ax)
            * smoothstep(0.20f, 0.30f, p_ref.y)
            * (1.0f - palmoplantar_mask);
        float chest_zone = smoothstep(0.39f, 0.43f, p_ref.y)
            * (1.0f - smoothstep(0.52f, 0.56f, p_ref.y))
            * smoothstep(0.095f, 0.138f, p_ref.z)
            * smoothstep(0.025f, 0.065f, ax);
        float dorsal_foot = (1.0f - smoothstep(-0.70f, -0.62f, p_ref.y))
            * smoothstep(0.03f, 0.15f, p_ref.z)
            * (1.0f - palmoplantar_mask);
        region_w = max(inner_wrist * 0.80f, max(chest_zone * 0.78f, dorsal_foot * 0.70f));
    }
    region_w *= (1.0f - nail_mask) * (1.0f - lip_mask) * (1.0f - palmoplantar_mask);
    if (region_w <= 0.005f) {
        return 0.0f;
    }
    float3 warp1 = float3(
        noise3d(p_ref * 28.0f + float3(3.1f, 7.4f, 1.9f)),
        noise3d(p_ref * 28.0f + float3(9.2f, 2.5f, 6.3f)),
        noise3d(p_ref * 28.0f + float3(5.7f, 8.1f, 4.4f))
    ) - float3(0.5f);
    float3 q_sub = p_ref * float3(86.0f, 56.0f, 86.0f) + warp1 * 2.3f;
    float r_sub = abs(noise3d(q_sub) - 0.5f);
    float sub_vein = (1.0f - smoothstep(0.004f, 0.030f, r_sub))
        * smoothstep(0.40f, 0.68f, noise3d(p_ref * 37.0f + float3(6.4f, 1.2f, 3.8f)));
    return clamp(sub_vein * 0.55f * region_w * strength, 0.0f, 0.75f);
}

R3D_INLINE float4 eval_cranial_chromatic_zones(float3 p_ref, float ax, float is_head, float lip_mask, float detail_keep) {
    if (is_head <= 0.01f) {
        return float4(0.0f);
    }
    float forehead_bone = smoothstep(0.818f, 0.848f, p_ref.y) * smoothstep(0.085f, 0.128f, p_ref.z);
    float jaw_rim = smoothstep(0.032f, 0.056f, ax)
        * smoothstep(0.702f, 0.718f, p_ref.y)
        * (1.0f - smoothstep(0.732f, 0.748f, p_ref.y));
    float warm_bone = clamp(forehead_bone + jaw_rim * 0.55f, 0.0f, 1.0f) * is_head;

    float malar = smoothstep(0.018f, 0.030f, ax) * (1.0f - smoothstep(0.054f, 0.068f, ax))
        * smoothstep(0.738f, 0.758f, p_ref.y) * (1.0f - smoothstep(0.788f, 0.806f, p_ref.y))
        * smoothstep(0.112f, 0.138f, p_ref.z);
    float nasal = (1.0f - smoothstep(0.012f, 0.025f, ax))
        * smoothstep(0.766f, 0.778f, p_ref.y) * (1.0f - smoothstep(0.812f, 0.826f, p_ref.y))
        * smoothstep(0.140f, 0.156f, p_ref.z);
    float ear_helix = smoothstep(0.062f, 0.078f, ax)
        * smoothstep(0.758f, 0.772f, p_ref.y) * (1.0f - smoothstep(0.816f, 0.828f, p_ref.y));
    float arterial_red = clamp(max(malar * 0.82f, max(nasal * 0.92f, ear_helix * 0.88f)), 0.0f, 1.0f) * is_head;

    float perioral_chin = (1.0f - smoothstep(0.024f, 0.044f, ax))
        * smoothstep(0.696f, 0.712f, p_ref.y) * (1.0f - smoothstep(0.756f, 0.768f, p_ref.y))
        * smoothstep(0.122f, 0.144f, p_ref.z)
        * (1.0f - lip_mask);
    float orbital_hollow = smoothstep(0.012f, 0.020f, ax) * (1.0f - smoothstep(0.042f, 0.054f, ax))
        * smoothstep(0.794f, 0.804f, p_ref.y) * (1.0f - smoothstep(0.818f, 0.828f, p_ref.y))
        * smoothstep(0.122f, 0.138f, p_ref.z);
    float cool_olive = clamp(max(perioral_chin * 0.85f, orbital_hollow * 0.70f), 0.0f, 1.0f) * is_head;

    float alar_crease = smoothstep(0.010f, 0.014f, ax) * (1.0f - smoothstep(0.021f, 0.026f, ax))
        * smoothstep(0.766f, 0.771f, p_ref.y) * (1.0f - smoothstep(0.781f, 0.788f, p_ref.y))
        * smoothstep(0.138f, 0.146f, p_ref.z);
    float cap_threads = 0.0f;
    if (alar_crease > 0.01f && detail_keep > 0.05f) {
        float3 cw = p_ref * 340.0f + float3(noise3d(p_ref * 120.0f) * 2.2f);
        float c1 = 1.0f - smoothstep(0.008f, 0.048f, abs(noise3d(cw) - 0.5f));
        cap_threads = c1 * smoothstep(0.42f, 0.68f, noise3d(p_ref * 95.0f + float3(3.1f, 1.7f, 5.9f)))
            * alar_crease * detail_keep;
    }

    return float4(warm_bone, arterial_red, cool_olive, cap_threads);
}

R3D_INLINE float cellular_spot_field_3d(float3 p_meters, float density_ctrl) {
    if (density_ctrl <= 0.01f) {
        return 0.0f;
    }
    float3 st = p_meters * 34.0f;
    float3 base = floor(st);
    float3 f_st = fract(st);
    float3 h = hash33(base + float3(7.1f, 13.7f, 29.3f));
    float spawn_thresh = 1.0f - (0.025f + 0.095f * density_ctrl);
    if (h.z < spawn_thresh) {
        return 0.0f;
    }
    float3 center = float3(0.22f) + 0.56f * h;
    float d = length(f_st - center);
    float radius = 0.028f + 0.024f * fract(h.x * 17.3f);
    return 1.0f - smoothstep(radius * 0.45f, radius, d);
}

/// Evaluates fibrotic scar mask & micro-groove using CPU-precomputed `scar_ab` and `scar_inv_len_sq`.
R3D_INLINE float2 eval_composable_scar(
    float3 p_ref,
    float4 scar_start_intensity,
    float3 scar_end,
    float4 scar_ab_inv_len_sq
) {
    float intensity = scar_start_intensity.w;
    float z_min = min(scar_start_intensity.z, scar_end.z);
    float z_max = max(scar_start_intensity.z, scar_end.z);
    if (intensity <= 0.005f || p_ref.z < z_min) {
        return float2(0.0f);
    }

    float wiggle = (noise3d(p_ref * 195.0f) - 0.5f) * 0.0017f;
    float2 q = p_ref.xy + float2(wiggle, wiggle * 0.6f);
    float2 pa = scar_start_intensity.xy;
    float2 ab_xy = scar_ab_inv_len_sq.xy;
    float inv_len2 = scar_ab_inv_len_sq.w;
    float t_seg = clamp(dot(q - pa, ab_xy) * inv_len2, 0.0f, 1.0f);
    float dist = length(q - (pa + ab_xy * t_seg));

    float end_taper = sin(t_seg * kPi);
    float half_w = (0.0007f + 0.0014f * end_taper) * (0.65f + 0.45f * intensity);
    if (dist > half_w * 2.8f) {
        return float2(0.0f);
    }
    float front_fade = (z_max > z_min + 1e-5f) ? smoothstep(z_min, z_max, p_ref.z) : 1.0f;
    float core = (1.0f - smoothstep(0.0f, half_w, dist)) * front_fade * intensity;
    float halo = (1.0f - smoothstep(half_w * 0.6f, half_w * 2.4f, dist)) * front_fade * intensity;
    float groove = (core * 1.25f - (halo - core) * 0.35f) * end_taper;
    return float2(clamp(halo * 0.85f + core * 0.4f, 0.0f, 1.0f), groove);
}

R3D_INLINE float quad_bezier_dist2(float2 p, float2 p0, float2 p1, float2 p2, R3D_INOUT(float, out_t)) {
    // 8-segment smooth analytical-curve evaluation with natural endpoint parameter `out_t in [0,1]`
    float best_d = 1e6f;
    float best_t = 0.0f;
    float2 prev = p0;
    for (int i = 1; i <= 8; ++i) {
        float t1 = float(i) * 0.125f;
        float om = 1.0f - t1;
        float2 cur = (om * om) * p0 + (2.0f * om * t1) * p1 + (t1 * t1) * p2;
        float2 ab = cur - prev;
        float denom = max(dot(ab, ab), 1e-10f);
        float u = clamp(dot(p - prev, ab) / denom, 0.0f, 1.0f);
        float d = length(p - (prev + ab * u));
        if (d < best_d) {
            best_d = d;
            best_t = (float(i - 1) + u) * 0.125f;
        }
        prev = cur;
    }
    out_t = best_t;
    return best_d;
}

R3D_INLINE float eval_curved_crease(float2 p, float2 p0, float2 p1, float2 p2, float core_w, float outer_w, float weight) {
    float t = 0.0f;
    float d = quad_bezier_dist2(p, p0, p1, p2, t);
    float taper = pow(max(sin(t * kPi), 0.0f), 0.38f);
    float w_eff = mix(outer_w * 0.52f, outer_w, taper);
    float c = 1.0f - smoothstep(core_w * 0.45f, max(w_eff, core_w + 1e-5f), d);
    return c * taper * weight;
}

R3D_INLINE float eval_acral_anatomical_creases(float3 p_ref, float ax, float palmoplantar_mask, bool cranial_zones) {
    if (!cranial_zones || palmoplantar_mask <= 0.08f) {
        return 0.0f;
    }
    // Fine organic skin warp so creases follow micro-dermal collagen tension naturally
    float2 warp2 = float2(
        (noise3d(p_ref * 240.0f) - 0.5f) * 0.00085f + (noise3d(p_ref * 540.0f) - 0.5f) * 0.00030f,
        (noise3d(p_ref * 240.0f + float3(7.3f, 2.1f, 5.9f)) - 0.5f) * 0.00085f
            + (noise3d(p_ref * 540.0f + float3(3.1f, 9.7f, 1.4f)) - 0.5f) * 0.00030f
    );
    float2 xz = float2(ax, p_ref.z) + warp2;
    float crease = 0.0f;

    // 1. Palmar & Volar Digital Flexion Creases (canonical Anny palm xz footprint)
    float hand_zone = smoothstep(0.18f, 0.58f, palmoplantar_mask)
        * smoothstep(0.438f, 0.455f, ax)
        * smoothstep(0.105f, 0.125f, p_ref.y)
        * (1.0f - smoothstep(0.242f, 0.262f, p_ref.y));
    if (hand_zone > 0.02f) {
        // Curved primary palmar creases (hairline 0.45..1.15 mm width, tapered ends!)
        // Radial thenar crease (life line) wrapping smoothly around the thenar eminence
        float c_thenar = eval_curved_crease(
            xz,
            float2(0.491f, 0.273f),
            float2(0.483f, 0.246f),
            float2(0.474f, 0.214f),
            0.00028f, 0.00118f, 0.92f
        );
        // Proximal transverse palmar crease (head line) gently arcing across mid-palm
        float c_prox = eval_curved_crease(
            xz,
            float2(0.492f, 0.271f),
            float2(0.504f, 0.256f),
            float2(0.517f, 0.233f),
            0.00026f, 0.00108f, 0.84f
        );
        // Distal transverse palmar crease (heart line) curving from ulnar border toward index-middle web
        float c_dist = eval_curved_crease(
            xz,
            float2(0.522f, 0.220f),
            float2(0.517f, 0.249f),
            float2(0.503f, 0.279f),
            0.00026f, 0.00112f, 0.88f
        );
        // Subtle longitudinal central crease (fate line)
        float c_fate = eval_curved_crease(
            xz,
            float2(0.482f, 0.218f),
            float2(0.496f, 0.238f),
            float2(0.507f, 0.258f),
            0.00020f, 0.00080f, 0.36f
        );
        // Delicate paired distal wrist flexion creases (rascette)
        float c_wrist = max(
            eval_curved_crease(xz, float2(0.464f, 0.204f), float2(0.475f, 0.201f), float2(0.486f, 0.197f), 0.00024f, 0.00095f, 0.56f),
            eval_curved_crease(xz, float2(0.469f, 0.210f), float2(0.479f, 0.207f), float2(0.489f, 0.203f), 0.00020f, 0.00080f, 0.40f)
        );

        // Delicate volar digital flexion creases (MCP, paired PIP, DIP across all 5 rays)
        float c_dig = 0.0f;
        // Thumb MCP & IP
        c_dig = max(c_dig, eval_curved_crease(xz, float2(0.453f, 0.263f), float2(0.459f, 0.267f), float2(0.464f, 0.269f), 0.00020f, 0.00082f, 0.68f));
        c_dig = max(c_dig, eval_curved_crease(xz, float2(0.445f, 0.290f), float2(0.450f, 0.293f), float2(0.455f, 0.295f), 0.00018f, 0.00072f, 0.62f));
        // Index MCP, PIP, DIP
        c_dig = max(c_dig, eval_curved_crease(xz, float2(0.498f, 0.293f), float2(0.503f, 0.292f), float2(0.508f, 0.290f), 0.00020f, 0.00078f, 0.66f));
        c_dig = max(c_dig, eval_curved_crease(xz, float2(0.502f, 0.313f), float2(0.508f, 0.312f), float2(0.513f, 0.311f), 0.00018f, 0.00072f, 0.64f));
        c_dig = max(c_dig, eval_curved_crease(xz, float2(0.505f, 0.332f), float2(0.510f, 0.332f), float2(0.514f, 0.331f), 0.00016f, 0.00064f, 0.54f));
        // Middle MCP, PIP, DIP
        c_dig = max(c_dig, eval_curved_crease(xz, float2(0.512f, 0.277f), float2(0.517f, 0.274f), float2(0.522f, 0.271f), 0.00020f, 0.00078f, 0.66f));
        c_dig = max(c_dig, eval_curved_crease(xz, float2(0.521f, 0.297f), float2(0.527f, 0.295f), float2(0.532f, 0.292f), 0.00018f, 0.00072f, 0.64f));
        c_dig = max(c_dig, eval_curved_crease(xz, float2(0.528f, 0.315f), float2(0.533f, 0.313f), float2(0.538f, 0.310f), 0.00016f, 0.00064f, 0.54f));
        // Ring MCP, PIP, DIP
        c_dig = max(c_dig, eval_curved_crease(xz, float2(0.522f, 0.257f), float2(0.528f, 0.254f), float2(0.533f, 0.250f), 0.00020f, 0.00076f, 0.64f));
        c_dig = max(c_dig, eval_curved_crease(xz, float2(0.533f, 0.273f), float2(0.538f, 0.270f), float2(0.543f, 0.267f), 0.00018f, 0.00070f, 0.62f));
        c_dig = max(c_dig, eval_curved_crease(xz, float2(0.542f, 0.287f), float2(0.546f, 0.285f), float2(0.550f, 0.282f), 0.00016f, 0.00062f, 0.52f));
        // Pinky MCP, PIP, DIP
        c_dig = max(c_dig, eval_curved_crease(xz, float2(0.525f, 0.235f), float2(0.530f, 0.232f), float2(0.535f, 0.229f), 0.00018f, 0.00072f, 0.60f));
        c_dig = max(c_dig, eval_curved_crease(xz, float2(0.534f, 0.245f), float2(0.538f, 0.243f), float2(0.542f, 0.241f), 0.00016f, 0.00066f, 0.58f));
        c_dig = max(c_dig, eval_curved_crease(xz, float2(0.540f, 0.252f), float2(0.543f, 0.251f), float2(0.546f, 0.249f), 0.00015f, 0.00058f, 0.48f));

        // Subtle secondary palmar reticulation (very fine organic lines in the hollow of the palm)
        float palm_hollow = smoothstep(0.472f, 0.492f, ax) * (1.0f - smoothstep(0.514f, 0.530f, ax))
            * smoothstep(0.212f, 0.232f, p_ref.z) * (1.0f - smoothstep(0.268f, 0.286f, p_ref.z));
        float fine_retic = pow(max(1.0f - abs(noise3d(p_ref * 360.0f + float3(warp2 * 180.0f, 0.0f)) * 2.0f - 1.0f), 0.0f), 5.0f)
            * palm_hollow * 0.24f;

        float c_major = max(c_thenar, max(c_prox, c_dist));
        crease = max(crease, max(max(c_major, max(c_fate, c_wrist)), max(c_dig, fine_retic)) * hand_zone);
    }

    // 2. Plantar Sole & Toe Creases (per-toe digitoplantar web sulci, IP creases, radiating medial-arch folds,
    //    anterior calcaneal step-off, and heel-rim dermal striae — matches palm/face anatomical fidelity!)
    float foot_zone = smoothstep(0.16f, 0.54f, palmoplantar_mask)
        * (1.0f - smoothstep(-0.788f, -0.770f, p_ref.y))
        * smoothstep(0.138f, 0.149f, ax);
    if (foot_zone > 0.02f) {
        // Stage 8C (Iter 2): Soft, organically feathered plantar digitoplantar & toe IP skin folds
        // (eliminates the razor-sharp 0.22 mm surgical knife-cuts & spurious `c_sub_web` slash across MH5
        //  in Clay & WorldNormal while keeping natural gentle anatomical creases on toes 1–5!).
        float c_web = 0.0f;
        // Hallux root sulcus (gentle feathered roll)
        c_web = max(c_web, eval_curved_crease(xz, float2(0.151f, 0.159f), float2(0.161f, 0.164f), float2(0.173f, 0.161f), 0.00062f, 0.00240f, 0.36f));
        // 2nd toe root sulcus
        c_web = max(c_web, eval_curved_crease(xz, float2(0.176f, 0.163f), float2(0.186f, 0.169f), float2(0.195f, 0.166f), 0.00058f, 0.00220f, 0.32f));
        // 3rd toe root sulcus
        c_web = max(c_web, eval_curved_crease(xz, float2(0.196f, 0.166f), float2(0.205f, 0.168f), float2(0.213f, 0.162f), 0.00056f, 0.00210f, 0.30f));
        // 4th toe root sulcus
        c_web = max(c_web, eval_curved_crease(xz, float2(0.213f, 0.160f), float2(0.220f, 0.157f), float2(0.227f, 0.152f), 0.00054f, 0.00200f, 0.26f));
        // 5th toe root sulcus (subtle medial-to-center crease, fading cleanly before lateral MH5 margin!)
        c_web = max(c_web, eval_curved_crease(xz, float2(0.227f, 0.150f), float2(0.233f, 0.147f), float2(0.238f, 0.143f), 0.00056f, 0.00210f, 0.20f));
        float c_sub_web = 0.0f;

        // Per-toe plantar interphalangeal flexion creases (soft delicate skin folds, zero hard rings)
        float c_toe_ip = 0.0f;
        c_toe_ip = max(c_toe_ip, eval_curved_crease(xz, float2(0.153f, 0.181f), float2(0.161f, 0.183f), float2(0.171f, 0.181f), 0.00050f, 0.00190f, 0.28f));
        c_toe_ip = max(c_toe_ip, eval_curved_crease(xz, float2(0.180f, 0.184f), float2(0.187f, 0.185f), float2(0.193f, 0.183f), 0.00046f, 0.00175f, 0.24f));
        c_toe_ip = max(c_toe_ip, eval_curved_crease(xz, float2(0.199f, 0.180f), float2(0.205f, 0.181f), float2(0.211f, 0.178f), 0.00046f, 0.00170f, 0.22f));
        c_toe_ip = max(c_toe_ip, eval_curved_crease(xz, float2(0.215f, 0.169f), float2(0.221f, 0.168f), float2(0.226f, 0.165f), 0.00044f, 0.00165f, 0.20f));
        c_toe_ip = max(c_toe_ip, eval_curved_crease(xz, float2(0.230f, 0.156f), float2(0.234f, 0.155f), float2(0.238f, 0.152f), 0.00044f, 0.00160f, 0.16f));

        // Stage 8B (Iter 2): Soft, organically undulating anatomical plantar skin tension creases
        // (warped along organic skin flow + broken naturally in amplitude so they NEVER look like
        //  ruler-drawn straight pen lines or tic-tac-toe grids on light or deep soles!).
        float2 xz_org = xz + float2(
            0.0022f * sin(xz.y * 85.0f + xz.x * 45.0f) + 0.0010f * cos(xz.y * 195.0f),
            0.0020f * cos(xz.x * 92.0f - xz.y * 55.0f) + 0.0009f * sin(xz.x * 210.0f)
        );
        float org_break = 0.55f + 0.45f * sin(xz.y * 140.0f + xz.x * 110.0f);
        float c_arch = 0.0f;
        // Soft curved medial-arch skin folds hugging the concave medial border (NOT straight across mid-sole!)
        c_arch = max(c_arch, eval_curved_crease(xz_org, float2(0.168f, 0.032f), float2(0.162f, 0.074f), float2(0.168f, 0.114f), 0.00028f, 0.00135f, 0.20f * org_break));
        c_arch = max(c_arch, eval_curved_crease(xz_org, float2(0.175f, 0.048f), float2(0.169f, 0.086f), float2(0.178f, 0.120f), 0.00026f, 0.00125f, 0.15f * org_break));

        // Delicate curved oblique forefoot flexion fold behind 1st–3rd metatarsal heads
        float c_fore = eval_curved_crease(xz_org, float2(0.158f, 0.120f), float2(0.180f, 0.128f), float2(0.204f, 0.121f), 0.00028f, 0.00140f, 0.16f * org_break);

        // Very subtle anterior calcaneal transition crease
        float c_calc = eval_curved_crease(
            xz_org,
            float2(0.168f, 0.018f),
            float2(0.186f, 0.025f),
            float2(0.204f, 0.019f),
            0.00032f,
            0.00150f,
            0.14f * org_break
        );

        float c_sole = max(
            max(max(c_web, c_sub_web * 0.72f), c_toe_ip),
            max(max(c_arch, c_fore), c_calc)
        );
        crease = max(crease, c_sole * foot_zone);
    }

    return clamp(crease, 0.0f, 1.0f);
}

R3D_INLINE float eval_directional_compression_furrows(float3 p_ref, float ax, float is_head, float palmoplantar_mask, bool cranial_zones) {
    float warp = (noise3d(p_ref * 135.0f) - 0.5f) * 2.4f + (noise3d(p_ref * 310.0f) - 0.5f) * 0.8f;

    if (cranial_zones && is_head > 0.5f) {
        float w_forehead = smoothstep(0.818f, 0.842f, p_ref.y) * smoothstep(0.085f, 0.125f, p_ref.z);
        float f_horiz = pow(max(0.5f + 0.5f * sin(p_ref.y * 560.0f + warp), 0.0f), 2.4f);

        float w_glabella = (1.0f - smoothstep(0.008f, 0.024f, ax))
            * smoothstep(0.802f, 0.814f, p_ref.y)
            * (1.0f - smoothstep(0.836f, 0.850f, p_ref.y))
            * smoothstep(0.122f, 0.142f, p_ref.z);
        float f_vert = pow(max(0.5f + 0.5f * sin(p_ref.x * 640.0f + warp * 0.8f), 0.0f), 2.6f);

        float2 eye_c = float2(0.0326f, 0.816f);
        float2 rel_eye = float2(ax, p_ref.y) - eye_c;
        float ang_eye = r3d_atan2(rel_eye.y, max(rel_eye.x, 1e-4f));
        float w_crows = smoothstep(0.012f, 0.024f, rel_eye.x)
            * (1.0f - smoothstep(0.034f, 0.048f, length(rel_eye)))
            * smoothstep(0.095f, 0.130f, p_ref.z);
        float f_crows = pow(max(0.5f + 0.5f * sin(ang_eye * 18.0f + warp * 0.7f), 0.0f), 2.4f);

        float diag_coord = (ax * 0.72f + (p_ref.y - 0.750f) * 0.69f) * 520.0f + warp;
        float f_diag = pow(max(0.5f + 0.5f * sin(diag_coord), 0.0f), 2.2f);
        float w_lower = (1.0f - clamp(w_forehead + w_glabella + w_crows, 0.0f, 1.0f))
            * smoothstep(0.715f, 0.745f, p_ref.y);

        return f_horiz * w_forehead + f_vert * w_glabella + f_crows * w_crows + f_diag * w_lower;
    }

    float organic_fold = pow(
        max(1.0f - abs(noise3d(p_ref * float3(210.0f, 320.0f, 210.0f) + float3(warp * 0.25f)) * 2.0f - 1.0f), 0.0f),
        2.4f
    );
    if (!cranial_zones) {
        return organic_fold * 0.65f;
    }

    float dorsal_fingers = smoothstep(0.492f, 0.512f, ax) * smoothstep(0.11f, 0.22f, p_ref.y) * (1.0f - palmoplantar_mask);
    float knuck_u = (ax * 0.55f - p_ref.y * 0.62f + p_ref.z * 0.56f) * 960.0f + warp * 0.9f;
    float knuckle_creases = pow(max(0.5f + 0.5f * sin(knuck_u), 0.0f), 3.0f) * dorsal_fingers;

    float acral_lines = eval_acral_anatomical_creases(p_ref, ax, palmoplantar_mask, cranial_zones) * 1.18f;

    float wrist_zone = smoothstep(0.455f, 0.470f, ax) * (1.0f - smoothstep(0.484f, 0.498f, ax))
        * smoothstep(0.200f, 0.255f, p_ref.y);
    float wrist_lines = pow(max(0.5f + 0.5f * sin((ax * 0.68f + p_ref.z * 0.58f) * 1050.0f + warp * 0.6f), 0.0f), 3.4f)
        * wrist_zone * 0.78f;

    float neck_zone = smoothstep(0.585f, 0.610f, p_ref.y) * (1.0f - smoothstep(0.665f, 0.685f, p_ref.y))
        * smoothstep(0.01f, 0.06f, p_ref.z);
    float neck_rings = pow(max(0.5f + 0.5f * sin(p_ref.y * 420.0f + warp * 0.5f), 0.0f), 3.2f) * neck_zone * 0.48f;

    return max(max(knuckle_creases, acral_lines), max(wrist_lines, max(neck_rings, organic_fold * 0.48f)));
}

R3D_INLINE float eval_resting_anatomical_creases(float3 p_ref, float ax, float is_head, float palmoplantar_mask, float age_rough, bool cranial_zones) {
    if (!cranial_zones || is_head > 0.5f) {
        return 0.0f;
    }
    float warp = (noise3d(p_ref * 185.0f) - 0.5f) * 0.0007f;
    float acral_rest = eval_acral_anatomical_creases(p_ref, ax, palmoplantar_mask, cranial_zones)
        * (0.58f + 0.22f * age_rough);

    float dorsal_fingers = smoothstep(0.494f, 0.514f, ax) * smoothstep(0.11f, 0.21f, p_ref.y) * (1.0f - palmoplantar_mask);
    float knuck_u = (ax * 0.55f - p_ref.y * 0.62f + p_ref.z * 0.56f) * 960.0f + warp * 950.0f;
    float knuckle_rest = pow(max(0.5f + 0.5f * sin(knuck_u), 0.0f), 4.0f) * dorsal_fingers * (0.28f + 0.26f * age_rough);

    return max(acral_rest, knuckle_rest);
}

R3D_INLINE float eval_anisotropic_micro_skin(float3 p_ref, float palmoplantar_mask, float is_head, bool cranial_zones) {
    // Stage 8: Band-limited 3-axis intersecting Langer rhomboid tension sulci + convex polygonal
    // epidermal cristae plateaus (eliminates moire banding at medium distances while resolving
    // organic micro-faceted skin relief under directional and grazing light!).
    float dp = length(r3d_fwidth(p_ref));
    float fw_s1 = dp * 2250.0f;
    float vis_s1 = 1.0f / (1.0f + fw_s1 * fw_s1 * 2.10f);
    float fw_s2 = dp * 4100.0f;
    float vis_s2 = 1.0f / (1.0f + fw_s2 * fw_s2 * 1.85f);

    float w1 = (noise3d(p_ref * 310.0f) - 0.5f) * 2.1f + (noise3d(p_ref * 720.0f) - 0.5f) * 0.75f;
    // Slight regional Langer tension orientation shift (facial/neck vs trunk/limbs)
    float aniso_y = mix(0.62f, 0.48f, is_head);
    float u1 = (p_ref.x * 0.80f + p_ref.y * aniso_y + p_ref.z * 0.44f) * 2080.0f + w1;
    float u2 = (-p_ref.x * 0.76f + p_ref.y * (aniso_y + 0.08f) - p_ref.z * 0.40f) * 2180.0f - w1 * 0.85f;
    float u3 = (p_ref.x * 0.24f - p_ref.y * 0.86f + p_ref.z * 0.45f) * 1820.0f + w1 * 0.65f;
    // Sharp V-grooved sulci separating convex polygonal epidermal cristae plateaus
    float g1 = pow(abs(sin(u1)), 0.52f);
    float g2 = pow(abs(sin(u2)), 0.52f);
    float g3 = pow(abs(sin(u3)), 0.58f);
    float cristae_pri = mix(0.68f, (g1 * g2 * 0.72f + g3 * 0.28f), vis_s1);
    float sec_u = (p_ref.x * 0.54f - p_ref.y * 0.71f + p_ref.z * 0.44f) * 4050.0f + w1 * 1.35f;
    float cristae_sec = mix(0.65f, pow(abs(sin(sec_u)), 0.55f), vis_s2);
    float diamond_sulci = clamp(cristae_pri * 0.76f + cristae_sec * 0.24f, 0.0f, 1.0f);

    if (palmoplantar_mask > 0.02f) {
        // Stage 8B: True Anatomical Papillary Dermatoglyphic Friction-Ridge Flow Fields (~0.44 mm pitch ONLY;
        // ZERO coarse 1.2 mm / 9 mm periodic wood-grain gratings! Resolves as silky curved papillary ridges
        // at close macro distance and filters seamlessly via Toksvig variance into velvety matte keratin!).
        float fw_hi = dp * 14200.0f;
        float vis_hi = 1.0f / (1.0f + fw_hi * fw_hi * 1.15f);

        float ax = abs(p_ref.x);
        // Smooth C^inf organic flow + subtle ridge-bifurcation minutiae modulation
        float flow_warp = 1.35f * sin(ax * 76.0f + p_ref.z * 62.0f)
            + 0.88f * cos(p_ref.z * 114.0f - ax * 94.0f + p_ref.y * 44.0f)
            + 0.48f * sin((ax * 0.61f + p_ref.z * 0.79f) * 260.0f);

        float ridge_coord = (p_ref.x * 0.62f + p_ref.z * 0.78f + p_ref.y * 0.22f);
        if (cranial_zones) {
            if (p_ref.y < -0.58f) {
                // Plantar Sole Dermatoglyphic Field:
                float2 heel_d = float2((ax - 0.194f) * 1.12f, (p_ref.z + 0.016f) * 0.92f);
                float phi_heel = length(heel_d);
                float w_heel = 1.0f - smoothstep(-0.004f, 0.036f, p_ref.z);

                float phi_arch = (ax - 0.165f) * 0.82f + (p_ref.z - 0.055f) * 0.57f
                    + 0.0040f * sin((p_ref.z - 0.045f) * 42.0f);
                float w_arch = smoothstep(-0.008f, 0.030f, p_ref.z)
                    * (1.0f - smoothstep(0.080f, 0.116f, p_ref.z));

                float2 ball_d = float2((ax - 0.192f) * 0.72f, (p_ref.z - 0.116f) * 1.28f);
                float phi_ball = length(ball_d) * 0.86f + (ax - 0.192f) * 0.34f;
                float w_ball = smoothstep(0.078f, 0.112f, p_ref.z)
                    * (1.0f - smoothstep(0.138f, 0.156f, p_ref.z));

                float phi_toe = (p_ref.z - 0.162f) * 0.92f - 0.0024f * cos((ax - 0.164f) * 374.0f);
                float w_toe = smoothstep(0.136f, 0.156f, p_ref.z);

                float w_sum = max(w_heel + w_arch + w_ball + w_toe, 1e-4f);
                ridge_coord = (phi_heel * w_heel + phi_arch * w_arch + phi_ball * w_ball + phi_toe * w_toe) / w_sum;
            } else if (ax > 0.43f) {
                // Palmar Hand Dermatoglyphic Field:
                float2 th_d = float2((ax - 0.466f) * 1.05f, (p_ref.z - 0.236f) * 0.90f);
                float phi_palm = length(th_d) * 0.65f + (ax * 0.55f + p_ref.z * 0.83f) * 0.35f;
                float2 dig_d = float2((ax - 0.520f) * 1.10f, (p_ref.z - 0.295f) * 0.92f);
                float phi_dig = length(dig_d) + 0.0012f * sin(p_ref.y * 140.0f);
                float w_dig = max(smoothstep(0.275f, 0.312f, p_ref.z), smoothstep(0.515f, 0.542f, ax));
                ridge_coord = mix(phi_palm, phi_dig, w_dig);
            }
        }

        // True ~0.44 mm papillary friction ridges (`14,200 rad/m`), band-limited cleanly by `vis_hi`
        float phase_hi = ridge_coord * 14200.0f + flow_warp;
        float ridge_wave_hi = pow(0.5f + 0.5f * sin(phase_hi), 0.74f);
        // Very subtle fine epidermal micro-grain (high-frequency non-periodic, zero visible stripes!)
        float fw_fine = dp * 3800.0f;
        float vis_fine = 1.0f / (1.0f + fw_fine * fw_fine * 2.2f);
        float fine_grain = (noise3d(p_ref * 1650.0f) - 0.5f) * 0.14f * vis_fine;
        float glabrous_val = clamp(mix(0.56f, ridge_wave_hi, vis_hi * 0.85f) + fine_grain, 0.0f, 1.0f);
        return mix(diamond_sulci, glabrous_val, clamp(palmoplantar_mask * 1.15f, 0.0f, 1.0f));
    }
    return diamond_sulci;
}

// Stage 8B: Whole-Body Regional Biophysical Chromatic & Roughness Heterogeneity
// Returns `(vascular_delta, melanin_delta, roughness_delta, warm_erythema)` strictly on `_is_body`,
// smoothly fading to `0.0` above `p_ref.y > 0.54` so the neck-to-head seam stays 100.0% invisible!
R3D_INLINE float4 eval_body_biophysical_zones(
    float3 p_ref,
    float  ax,
    float  is_body,
    float  palmo_mask,
    float  nail_plate,
    float  detail_keep
) {
    float body_gate = is_body * (1.0f - smoothstep(0.52f, 0.60f, p_ref.y))
        * (1.0f - palmo_mask) * (1.0f - nail_plate) * detail_keep;
    if (body_gate <= 0.005f) {
        return float4(0.0f);
    }

    // Meso-scale living capillary & pigment mottling (2–7 cm organic physiological variation)
    float meso_v = (noise3d(p_ref * 24.0f + float3(3.1f, 1.7f, 5.4f)) * 0.62f
        + noise3d(p_ref * 68.0f + float3(9.4f, 2.3f, 7.1f)) * 0.38f - 0.5f);
    float meso_m = (noise3d(p_ref * 19.0f + float3(13.7f, 6.2f, 2.8f)) * 0.65f
        + noise3d(p_ref * 54.0f + float3(4.2f, 11.5f, 8.9f)) * 0.35f - 0.5f);

    // Bony & extensor prominence warmth (knees/patellae, elbows, ankles/malleoli, shoulders/acromion, knuckles)
    float knee_p = exp(-pow((p_ref.y + 0.390f) / 0.052f, 2.0f) - pow((ax - 0.135f) / 0.055f, 2.0f))
        * smoothstep(0.005f, 0.052f, p_ref.z);
    float elbow_p = exp(-pow((p_ref.y - 0.382f) / 0.048f, 2.0f) - pow((ax - 0.352f) / 0.052f, 2.0f))
        * smoothstep(0.02f, -0.025f, p_ref.z);
    float ankle_p = exp(-pow((p_ref.y + 0.735f) / 0.048f, 2.0f)) * smoothstep(0.145f, 0.185f, ax);
    float shoulder_p = exp(-pow((p_ref.y - 0.535f) / 0.055f, 2.0f) - pow((ax - 0.185f) / 0.065f, 2.0f));
    float chest_p = smoothstep(0.32f, 0.50f, p_ref.y) * (1.0f - smoothstep(0.12f, 0.24f, ax))
        * smoothstep(0.04f, 0.11f, p_ref.z);
    float knuckle_p = smoothstep(0.495f, 0.525f, ax) * smoothstep(0.10f, 0.22f, p_ref.y);
    float glute_fold = exp(-pow((p_ref.y + 0.028f) / 0.038f, 2.0f)) * smoothstep(-0.02f, -0.085f, p_ref.z)
        * smoothstep(0.015f, 0.055f, ax);

    float prom_erythema = clamp(
        knee_p * 0.58f + elbow_p * 0.55f + ankle_p * 0.48f + shoulder_p * 0.36f
            + chest_p * 0.30f + knuckle_p * 0.45f + glute_fold * 0.32f,
        0.0f, 1.0f
    );

    // Regional roughness modulation: dewier seborrhoeic upper chest/back/shoulders vs drier shins/knees/elbows/ankles
    float shin_dry = smoothstep(-0.36f, -0.44f, p_ref.y) * smoothstep(-0.78f, -0.68f, p_ref.y)
        * smoothstep(0.00f, 0.045f, p_ref.z);
    float extensor_dry = clamp(knee_p * 0.75f + elbow_p * 0.85f + ankle_p * 0.65f + shin_dry * 0.55f + knuckle_p * 0.60f, 0.0f, 1.0f);
    float seborr_smooth = clamp(chest_p * 0.75f + shoulder_p * 0.55f, 0.0f, 1.0f);

    float vasc_d = (meso_v * 0.14f + prom_erythema * 0.11f) * body_gate;
    float mel_d = (meso_m * 0.022f + (knee_p + elbow_p) * 0.014f) * body_gate;
    float rough_d = (extensor_dry * 0.072f - seborr_smooth * 0.045f + meso_m * 0.032f) * body_gate;
    return float4(vasc_d, mel_d, rough_d, prom_erythema * body_gate);
}

R3D_INLINE float3 compute_composable_chromophore_albedo(
    float3 primary_ext,
    float3 secondary_ext,
    float  base_pigment,
    float  pigment_warmth,
    float  opt_depth_scale,
    float  conc_exponent,
    float3 substrate_scatter,
    float3 perfusion_ext,
    float  perfusion_density,
    float  perfusion_opt_scale,
    float3 venous_tint,
    float  under_cavity_venous,
    float  friction_pad_lightening,
    float  thickness_scale,
    float  radial_landmark_pigment,
    float  follicle_shadow_ctrl,
    float  mucosal_vermilion_ctrl,
    float  vascular_zone,
    float4 cranial_zones,
    float  lip_mask,
    float  white_roll,
    float  wetline,
    float  areola_mask,
    float  papilla_mask,
    float  palmoplantar_mask,
    float  orbital_dark,
    float  beard_mask,
    float  scar_mask,
    float  vein_mask,
    float  tendon_mask,
    float  epidermal_detail_delta
) {
    float palmo_mask_c = clamp(palmoplantar_mask, 0.0f, 1.0f);
    // Stage 8B Biophysical DKK1 Melanocyte Inhibition (Yamaguchi et al. 2004/2007):
    // Keeps constitutive baseline warmth intact on light Fitzpatrick I–III soles/palms (never bleaching
    // into dead neutral grey!), while authentically lightening Fitzpatrick IV–VI palms & soles into warm rosy-tan!
    float cm_norm = pow(clamp(base_pigment / 0.96f, 0.0005f, 1.0f), 1.6666667f);
    float dkk1_pigment_scale = mix(0.14f, 0.86f, smoothstep(0.24f, 0.58f, base_pigment));
    float eff_lightening = max(friction_pad_lightening, 0.68f * smoothstep(0.36f, 0.75f, base_pigment));
    float acral_atten = clamp(palmo_mask_c * eff_lightening * dkk1_pigment_scale, 0.0f, 0.82f);
    float cm_acral = cm_norm * (1.0f - acral_atten);
    float m_base_acral = clamp(pow(max(cm_acral, 0.0001f), 0.60f) * 0.96f, 0.015f, 0.985f);
    // Subtle feathered dorsal-ventral Wallace's line border transition
    float wallace_line = palmo_mask_c * (1.0f - palmo_mask_c) * 4.0f * smoothstep(0.22f, 0.62f, base_pigment);
    float areola_mel_boost = kSpecHasLandmarks
        ? ((areola_mask * 0.22f + papilla_mask * 0.11f) * radial_landmark_pigment * (1.0f - base_pigment * 0.56f))
        : 0.0f;

    float m = clamp(m_base_acral + wallace_line * 0.022f + areola_mel_boost + epidermal_detail_delta, 0.015f, 0.985f);
    float local_warmth = clamp(
        pigment_warmth
            + wallace_line * 0.10f
            + palmo_mask_c * 0.24f * (1.0f - m * 0.40f)
            + (kSpecHasLandmarks ? (areola_mask * 0.18f * radial_landmark_pigment) : 0.0f)
            + cranial_zones.x * 0.12f * (1.0f - m * 0.5f),
        0.0f,
        1.0f
    );

    float3 mel_sigma = mix(primary_ext, secondary_ext, local_warmth);
    float mel_concentration = pow(m, conc_exponent) * opt_depth_scale;
    float3 epidermal_transmittance = exp(-mel_sigma * mel_concentration);

    float areola_blood = kSpecHasLandmarks
        ? ((areola_mask * 0.42f + papilla_mask * 0.28f) * clamp(radial_landmark_pigment, 0.0f, 1.4f))
        : 0.0f;
    // Calibrated palmoplantar papillary capillary perfusion (warm living vascularity, zero bruised brown!)
    float palmo_blood = palmo_mask_c * (0.04f + 0.10f * clamp(vascular_zone - 0.34f, -0.06f, 0.30f));
    float zone_blood_delta = cranial_zones.y * 0.18f - cranial_zones.x * 0.06f - tendon_mask * 0.10f - white_roll * 0.12f;
    float blood = clamp(
        perfusion_density * (0.28f + 0.88f * clamp(vascular_zone + zone_blood_delta, 0.02f, 1.75f)) + areola_blood + palmo_blood,
        0.0f,
        1.90f
    );
    float3 dermal_scatter = substrate_scatter * exp(-perfusion_ext * (blood * perfusion_opt_scale));

    float3 skin_rgb = epidermal_transmittance * dermal_scatter;

    // Stage 8B (Iter 2): Living Glabrous Palmoplantar Chromophores — warm creamy-peach/ivory stratum corneum
    // + clean rosy-coral arteriolar blush on pulps/rims (eliminates BOTH cement-grey AND orange-brown blotches!)
    if (palmo_mask_c > 0.005f) {
        float mel_vis = 1.0f - pow(m, 0.90f) * 0.62f;
        float pulp_rosy = smoothstep(0.32f, 0.50f, vascular_zone);
        // Subtle intrinsic stratum-corneum keratin & β-carotene blue absorption -> warm living ivory-peach
        float3 ker_absorb = exp(-float3(0.022f, 0.105f, 0.275f) * (palmo_mask_c * (0.55f + 0.45f * mel_vis)));
        skin_rgb *= ker_absorb;
        // Clean rosy-pink oxygenated arteriolar blush on toe/finger pulps & peripheral margins
        float3 hb_oxy_coral = mix(
            skin_rgb * float3(1.10f, 0.94f, 0.90f) + float3(0.026f, 0.008f, 0.009f),
            float3(0.78f, 0.44f, 0.41f),
            0.18f * mel_vis
        );
        float blush_w = clamp(palmo_mask_c * (0.14f + 0.30f * pulp_rosy) * mel_vis, 0.0f, 0.46f);
        skin_rgb = mix(skin_rgb, clamp(hb_oxy_coral, float3(0.03f), float3(0.95f)), blush_w);
    }

    if (kSpecHasLandmarks) {
        if (cranial_zones.z > 0.005f) {
            float olive_vis = cranial_zones.z * (1.0f - pow(m, 0.9f) * 0.65f) * 0.34f;
            skin_rgb *= mix(float3(1.0f), float3(0.945f, 0.975f, 0.995f), olive_vis);
        }
        if (cranial_zones.w > 0.003f) {
            float cap_vis = cranial_zones.w * (1.0f - pow(m, 0.85f) * 0.82f);
            skin_rgb = mix(skin_rgb, skin_rgb * float3(0.92f, 0.42f, 0.44f), clamp(cap_vis * 0.48f, 0.0f, 0.42f));
        }
    }

    if (kSpecHasTubularRelief && vein_mask > 0.002f) {
        float dermal_visibility = (1.0f - pow(m, 0.82f) * 0.76f) / max(sqrt(max(thickness_scale, 1e-4f)), 0.62f);
        skin_rgb = mix(skin_rgb, skin_rgb * venous_tint, clamp(vein_mask * dermal_visibility * 0.72f, 0.0f, 0.62f));
    }

    float dark_circle = clamp(orbital_dark * under_cavity_venous, 0.0f, 0.85f);
    skin_rgb = mix(skin_rgb, skin_rgb * float3(0.36f, 0.23f, 0.28f) * 1.45f, dark_circle * 0.55f);

    float follicle_shadow = clamp(beard_mask * follicle_shadow_ctrl, 0.0f, 0.9f);
    float3 cool_follicle = mix(float3(0.42f, 0.44f, 0.48f), float3(0.24f, 0.23f, 0.25f), m);
    skin_rgb = mix(skin_rgb, skin_rgb * cool_follicle * 1.35f, follicle_shadow * 0.48f);

    if (kSpecHasMucosalZone) {
        if (white_roll > 0.005f) {
            skin_rgb = mix(
                skin_rgb,
                clamp(skin_rgb * float3(1.06f, 1.05f, 1.04f) + float3(0.012f, 0.010f, 0.009f), float3(0.0f), float3(0.96f)),
                white_roll * 0.48f
            );
        }
        if (lip_mask > 0.005f) {
            float3 lip_pigment = mix(float3(0.68f, 0.24f, 0.25f), float3(0.22f, 0.08f, 0.09f), pow(m, 1.15f) * 0.82f);
            float3 wet_mucosa  = mix(float3(0.58f, 0.16f, 0.19f), float3(0.19f, 0.06f, 0.075f), pow(m, 1.10f) * 0.80f);
            float3 target_lip = mix(lip_pigment, wet_mucosa, wetline * 0.65f);
            float3 lip_red_boost = mix(skin_rgb, target_lip, clamp(mucosal_vermilion_ctrl * 0.78f, 0.0f, 0.96f));
            skin_rgb = mix(skin_rgb, lip_red_boost, smoothstep(0.05f, 0.75f, lip_mask));
        }
    }

    if (kSpecHasScar && scar_mask > 0.005f) {
        float3 fibrotic_collagen = mix(float3(0.84f, 0.63f, 0.62f), skin_rgb * 1.28f + float3(0.07f, 0.03f, 0.03f), 0.52f);
        skin_rgb = mix(skin_rgb, clamp(fibrotic_collagen, float3(0.04f), float3(0.94f)), scar_mask * 0.68f);
    }

    return clamp(skin_rgb, float3(0.01f), float3(0.98f));
}

// ============================================================================
// Class 7: RefractiveChamber Surface Evaluation (1:1 eye_interior.mat)
// ============================================================================

struct ChamberSurfaceEval {
    float3 albedo;
    float3 N;
    float  roughness;
    float  clearcoat;
    float  clearcoat_rough;
    float  mat_ao;
};

R3D_INLINE ChamberSurfaceEval eval_refractive_chamber_surface(
    GpuRefractiveChamberMaterial mat,
    float3                       world_pos,
    float3x3                     tbn,
    float3                       V,
    float4                       masks,
    float2                       uv
) {
    float iris_vgroup = clamp(masks.r, 0.0f, 1.0f);
    bool use_primary = (masks.b > 0.5f);
    float2 centered_raw = uv - float2(0.5f);
    float r_raw = length(centered_raw);

    float3 base_n = tbn[2];
    float3 dpdx_pos = r3d_dfdx(world_pos);
    float3 dpdy_pos = r3d_dfdy(world_pos);
    float2 duv_dx = r3d_dfdx(centered_raw);
    float2 duv_dy = r3d_dfdy(centered_raw);
    float det = duv_dx.x * duv_dy.y - duv_dx.y * duv_dx.x;
    float inv_det = (abs(det) > 1e-10f) ? (1.0f / det) : 0.0f;
    float3 p_u = (dpdx_pos * duv_dy.y - dpdy_pos * duv_dx.y) * inv_det;
    float3 p_v = (-dpdx_pos * duv_dy.x + dpdy_pos * duv_dx.x) * inv_det;
    float3 t_u = safe_norm3(p_u, float3(1.0f, 0.0f, 0.0f));
    float3 t_v = safe_norm3(p_v, float3(0.0f, 1.0f, 0.0f));
    float uv_per_meter = clamp(1.0f / max(0.5f * (length(p_u) + length(p_v)), 1e-4f), 18.0f, 48.0f);

    float inv_ior = mat.chamber_optics.x;
    float peak_depth_m = mat.chamber_optics.z;
    float dome_uv_r = max(mat.chamber_optics.w, 0.05f);
    float dome_bulge = mat.dome_and_dynamics.x;
    float collarette_pos = mat.dome_and_dynamics.y;

    float2 centered = centered_raw;
    float dome_gate = smoothstep(dome_uv_r + 0.017f, max(dome_uv_r - 0.050f, 0.01f), r_raw);
    if (dome_gate > 1e-3f && abs(det) > 1e-10f && peak_depth_m > 1e-6f) {
        float dome_norm_r = clamp(r_raw / dome_uv_r, 0.0f, 1.0f);
        float3 radial_w = safe_norm3(t_u * centered_raw.x + t_v * centered_raw.y + base_n * 1e-4f, base_n);
        float3 n_cornea = safe_norm3(base_n + radial_w * (dome_norm_r * dome_bulge), base_n);
        float3 refracted_ray = refract(-V, n_cornea, inv_ior);
        float chamber_depth = peak_depth_m * max(1.0f - dome_norm_r * dome_norm_r, 0.0f);
        float cos_in = max(dot(-refracted_ray, base_n), 0.30f);
        float3 delta_w = refracted_ray * (chamber_depth / cos_in);
        float2 parallax_uv = float2(dot(delta_w, t_u), dot(delta_w, t_v)) * uv_per_meter;
        centered = centered_raw + parallax_uv * dome_gate;
    }

    float4 side_iris_cm = use_primary ? mat.primary_tint_conc : mat.secondary_tint_conc;
    float4 side_params = use_primary ? mat.primary_params : mat.secondary_params;
    float iris_scale = use_primary ? mat.zone_scales_tints.x : mat.zone_scales_tints.y;
    float substrate_tint = use_primary ? mat.zone_scales_tints.z : mat.zone_scales_tints.w;

    float raw_c_len = length(centered);
    float r = raw_c_len / max(iris_scale, 0.5f);
    float pupil_dil = clamp(side_params.w / 2.2f, -1.0f, 1.0f);
    float pupil_inner = clamp(0.045f + pupil_dil * 0.026f, 0.019f, 0.075f);
    float pupil_outer = pupil_inner + 0.011f;
    float pupil_edge = smoothstep(pupil_outer, pupil_inner, r);
    float iris_outer = max(smoothstep(0.194f, 0.174f, r), smoothstep(0.22f, 0.65f, iris_vgroup) * smoothstep(0.22f, 0.185f, r) * (1.0f - dome_gate * 0.5f));
    float iris_start = pupil_inner + 0.002f;
    float iris_t = clamp((r - iris_start) / max(0.186f - iris_start, 0.04f), 0.0f, 1.0f);

    float mel = clamp(side_iris_cm.w, 0.0f, 1.0f);
    float deep_mel = smoothstep(0.68f, 0.96f, mel);
    float3 bio_iris = mix(mat.pigment_ramp0.xyz, mat.pigment_ramp1.xyz, smoothstep(0.0f, 0.48f, mel));
    bio_iris = mix(bio_iris, mat.pigment_ramp2.xyz, smoothstep(0.38f, 0.92f, mel));
    bio_iris = mix(bio_iris, mat.pigment_ramp3.xyz, deep_mel);
    float3 iris_col = mix(bio_iris, side_iris_cm.rgb * (0.45f + 0.75f * bio_iris), 0.55f);

    float2 angle_coord = (raw_c_len > 1e-5f) ? (centered / raw_c_len) : float2(1.0f, 0.0f);
    float fiber_fine = fbm2d(angle_coord * 15.0f + float2(iris_t * 3.4f, 0.0f));
    float fiber_coarse = fbm2d(angle_coord * 6.5f - float2(iris_t * 1.8f, 2.4f));
    float crypts = smoothstep(0.60f, 0.22f, fbm2d(angle_coord * 8.5f + float2(iris_t * 5.0f, 6.2f)));
    float fibers = mix(0.5f, fiber_fine * 0.65f + fiber_coarse * 0.35f, clamp(side_params.z, 0.0f, 1.5f));

    float collarette = exp(-pow((iris_t - collarette_pos) / 0.13f, 2.0f));
    float3 collarette_col = mix(float3(0.70f, 0.51f, 0.21f), float3(0.35f, 0.16f, 0.05f), mel);
    collarette_col = mix(collarette_col, float3(0.088f, 0.038f, 0.013f), deep_mel);
    iris_col = mix(
        iris_col * (0.56f + 0.90f * fibers) * (1.0f - crypts * 0.24f * clamp(side_params.z, 0.0f, 1.5f)),
        collarette_col * (0.76f + 0.50f * fibers),
        collarette * 0.54f
    );
    float pupil_ruff = exp(-pow(iris_t / 0.065f, 2.0f));
    iris_col = mix(iris_col, float3(0.09f, 0.04f, 0.02f), pupil_ruff * 0.48f);

    float3 key_w = safe_norm3(float3(mat.light_xy_pad.x, mat.light_xy_pad.y, 0.72f), float3(0.0f, 0.5f, 0.866f));
    float2 key_uv = safe_norm2(float2(dot(key_w, t_u), dot(key_w, t_v)), float2(1.0f, 0.0f));
    float caustic_opp = clamp(dot(-angle_coord, key_uv), 1e-4f, 1.0f);
    float caustic_focus = pow(caustic_opp, 2.1f) * sin(iris_t * kPi) * (1.0f - pupil_edge) * iris_outer * (1.0f - 0.65f * deep_mel);
    iris_col += (iris_col * (0.62f + 0.40f * fibers) + float3(0.09f, 0.075f, 0.045f) * (1.0f - mel * 0.45f)) * caustic_focus * 0.92f;

    float limbal = smoothstep(0.66f, 0.97f, iris_t) * clamp(side_params.x, 0.0f, 2.0f);
    iris_col *= clamp(1.0f - limbal * 0.76f, 0.10f, 1.0f);

    float3 sclera_col = mat.substrate_base_pad.xyz
        + float3(0.045f * substrate_tint, 0.015f * substrate_tint, -0.055f * substrate_tint);
    float sclera_t = clamp((r - 0.184f) / 0.28f, 0.0f, 1.0f);
    float vein_a = abs(fbm2d(angle_coord * 9.5f + float2(r * 19.0f, 4.1f)) - 0.5f);
    float vein_b = abs(fbm2d(angle_coord * 17.0f - float2(r * 28.0f, 1.7f)) - 0.5f);
    float veins = ((1.0f - smoothstep(0.0f, 0.058f, vein_a)) * 0.72f + (1.0f - smoothstep(0.0f, 0.036f, vein_b)) * 0.35f)
        * smoothstep(0.03f, 0.50f, sclera_t) * clamp(side_params.y, 0.0f, 2.0f);
    sclera_col = mix(sclera_col, mat.substrate_vessel_pad.xyz, clamp(veins, 0.0f, 1.0f) * 0.46f);
    sclera_col = mix(sclera_col, mat.substrate_base_pad.xyz * float3(0.91f, 0.85f, 0.82f), sclera_t * 0.36f);

    float3 final_col = mix(sclera_col, clamp(iris_col, float3(0.0f), float3(1.4f)), iris_outer);
    final_col = mix(final_col, float3(0.005f, 0.005f, 0.008f), pupil_edge);

    float lid_closure = clamp(mat.dome_and_dynamics.z, 0.0f, 1.0f);
    float gaze_pitch = mat.dome_and_dynamics.w;
    float shadow_atten = 1.0f;
    if (abs(det) > 1e-10f) {
        float3 offset_m = p_u * centered_raw.x + p_v * centered_raw.y;
        float dy_rel_m = offset_m.y - sin(gaze_pitch) * 0.0115f;
        float horiz_m = abs(offset_m.x);
        float arch_drop_m = 0.0016f * clamp((horiz_m / 0.010f) * (horiz_m / 0.010f), 0.0f, 1.4f);

        float upper_margin_m = 0.0038f - arch_drop_m - lid_closure * 0.0074f;
        float upper_penumbra = smoothstep(upper_margin_m - 0.0028f, upper_margin_m + 0.0007f, dy_rel_m);
        float lash_stripes = (0.5f + 0.5f * sin(offset_m.x * 5200.0f + noise2d(centered_raw * 35.0f) * 1.9f))
            * smoothstep(upper_margin_m - 0.0036f, upper_margin_m - 0.0002f, dy_rel_m)
            * (1.0f - upper_penumbra * 0.65f);

        float lower_margin_m = -0.0044f + arch_drop_m * 0.72f + lid_closure * 0.0018f;
        float lower_ao = smoothstep(lower_margin_m + 0.0015f, lower_margin_m - 0.0016f, dy_rel_m);

        shadow_atten = clamp((1.0f - upper_penumbra * 0.64f - lash_stripes * 0.15f) * (1.0f - lower_ao * 0.28f), 0.16f, 1.0f);
        float3 warm_lid_tint = mix(float3(0.40f, 0.23f, 0.21f), float3(1.0f), shadow_atten);
        final_col *= mix(float3(shadow_atten), warm_lid_tint, 0.46f);
    }

    float3 world_rad = t_u * centered.x + t_v * centered.y;
    float3 concave_w = safe_norm3(base_n - world_rad * (2.4f * iris_outer * (1.0f - pupil_edge)), base_n);
    float3 local_n = transpose(tbn) * concave_w;
    local_n.z = max(local_n.z, 0.20f);
    float3 N = safe_norm3(tbn * safe_norm3_default(local_n), base_n);

    ChamberSurfaceEval ev;
    ev.albedo = clamp(final_col, float3(0.0f), float3(1.0f));
    ev.N = N;
    ev.roughness = apply_specular_aa(mix(0.10f, 0.42f, iris_outer * 0.88f), base_n);
    ev.clearcoat = mix(0.92f, 0.28f, iris_outer);
    ev.clearcoat_rough = 0.028f;
    ev.mat_ao = clamp(shadow_atten, 0.20f, 1.0f);
    return ev;
}

// ============================================================================
// Class 8: MineralizedWetSurface Evaluation (1:1 oral.mat)
// ============================================================================

struct MineralizedWetEval {
    float3 albedo;
    float3 N;
    float3 f0;
    float  roughness;
    float  wet_coat;
    float  wet_coat_rough;
    float  thickness;
    float3 subsurface_color;
    float  mat_ao;
};

R3D_INLINE MineralizedWetEval eval_mineralized_wet_surface(
    GpuMineralizedWetMaterial mat,
    float3                    world_pos,
    float3x3                  tbn,
    float4                    c,
    float2                    uv,
    float2                    uv1
) {
    float tooth_mask = clamp(c.r, 0.0f, 1.0f);
    float tongue_mask = clamp(c.g, 0.0f, 1.0f);
    float attr_b = clamp(c.b, 0.0f, 1.0f);
    float attr_a = clamp(c.a, 0.0f, 1.0f);
    float anterior = clamp(uv1.x, 0.0f, 1.0f);
    float raw_uvby = max(uv1.y, 0.0f);
    float tooth_select_mode = floor(raw_uvby + 1e-4f);
    float per_tooth_trans = clamp(raw_uvby - tooth_select_mode, 0.0f, 1.0f);
    float has_tooth_attrs = ((c.b > 0.001f) || (raw_uvby > 0.001f)) ? 1.0f : 0.0f;

    float whiteness = clamp(mat.oral_core.x + (attr_b - 0.5f) * 0.52f * has_tooth_attrs, 0.0f, 1.0f);
    float wetness = mix(mat.oral_core.y, mat.oral_detail.y, tongue_mask);
    float enamel_gloss = clamp(mat.oral_detail.x, 0.0f, 1.0f);
    float stylize = mat.oral_core.z;
    float aperture = clamp(mat.oral_core.w, 0.0f, 1.0f);

    float open_gate = mix(0.20f, 1.0f, smoothstep(0.02f, 0.68f, aperture));
    float depth_curve = pow(max(anterior, 1e-4f), mix(2.45f, 0.92f, aperture));
    float cervical_zone = (1.0f - smoothstep(0.34f, 0.88f, tooth_mask)) * (1.0f - tongue_mask);
    float lip_overhang_shadow = cervical_zone * mix(0.60f, 0.16f, smoothstep(0.08f, 0.82f, aperture));
    float cavity_light = clamp(mix(0.035f, 1.0f, depth_curve * open_gate) * (1.0f - lip_overhang_shadow), 0.035f, 1.0f);

    float3 tooth_body = mix(mat.dentine_freq.xyz, mat.enamel_ao.xyz, whiteness);
    float3 cervical_dentine = mix(mat.cervical_dentine_meniscus.xyz, tooth_body, smoothstep(0.32f, 0.82f, tooth_mask));
    float incisal_edge = smoothstep(0.84f, 0.995f, tooth_mask);
    float trans_eff = (has_tooth_attrs > 0.5f) ? (0.20f + 0.48f * per_tooth_trans) : 0.36f;
    float3 tooth_col = mix(cervical_dentine, mix(tooth_body, mat.incisal_opalescence_pad.xyz, trans_eff), incisal_edge);
    float stain_amt = attr_a * has_tooth_attrs * (1.0f - smoothstep(0.35f, 0.86f, tooth_mask));
    tooth_col = mix(tooth_col, mat.cervical_stain_pad.xyz, stain_amt * 0.58f);
    float perikymata = sin(uv.y * mat.dentine_freq.w + noise2d(uv * 45.0f) * 2.0f) * 0.5f + 0.5f;
    float embrasure_ao = 1.0f - (1.0f - smoothstep(0.32f, 0.62f, tooth_mask)) * smoothstep(0.08f, 0.32f, tooth_mask) * mat.enamel_ao.w;
    tooth_col *= embrasure_ao;

    float gum_mottle = (noise2d(uv * 130.0f) - 0.5f) * 0.06f;
    float stipple = (noise2d(uv * 420.0f) - 0.5f) * 0.03f;
    float3 gum_col = mat.mucosa_base_pad.xyz + float3(gum_mottle + stipple, 0.0f, 0.0f);
    float gingival_margin = exp(-pow((tooth_mask - 0.36f) / 0.13f, 2.0f)) * (1.0f - tongue_mask);
    gum_col = mix(gum_col, mat.mucosa_margin_pad.xyz, gingival_margin * 0.48f);
    gum_col = mix(gum_col, mat.mucosa_pigment_pad.xyz, attr_b * has_tooth_attrs * 0.68f);

    float saliva_meniscus = exp(-pow((tooth_mask - 0.44f) / 0.105f, 2.0f)) * (1.0f - tongue_mask) * wetness;

    float filiform = voronoi_cells_2d(uv, mat.papillae_light_freq0.w);
    float fungiform = smoothstep(0.72f, 0.92f, voronoi_cells_2d(uv + float2(0.31f, 0.17f), mat.papillae_dark_freq1.w));
    float t_col_ctrl = clamp(mat.oral_detail.z, 0.0f, 1.0f);
    float3 tongue_base = mix(mat.papillae_light_freq0.xyz, mat.papillae_dark_freq1.xyz, t_col_ctrl);
    float3 tongue_col = mix(tongue_base, mat.papillae_filiform_pad.xyz, filiform * 0.62f);
    tongue_col = mix(tongue_col, mat.papillae_fungiform_pad.xyz, fungiform * 0.55f);

    float is_tooth = smoothstep(0.30f, 0.64f, tooth_mask);
    float3 col = mix(gum_col, tooth_col, is_tooth);
    col *= 1.0f - saliva_meniscus * 0.10f;
    col = mix(col, tongue_col, tongue_mask);

    float3 warm_cavity_atten = mix(mat.cavity_deep_tint_pad.xyz, float3(1.0f), smoothstep(0.02f, 0.78f, cavity_light));
    col *= warm_cavity_atten;

    if (tooth_select_mode >= 0.5f && tooth_mask > 0.35f) {
        float3 sel_rgb = (tooth_select_mode >= 1.5f) ? mat.selection_secondary_pad.xyz : mat.selection_primary_pad.xyz;
        float sel_mix = ((tooth_select_mode >= 1.5f) ? 0.44f : 0.28f) * smoothstep(0.32f, 0.65f, tooth_mask);
        col = mix(col, sel_rgb, sel_mix);
    }

    float3 base_n = tbn[2];
    float3 N = base_n;
    if (kSpecHasMicroRelief) {
        float oral_height = (filiform * 0.72f + fungiform * 0.45f) * tongue_mask
            + perikymata * tooth_mask * (1.0f - tongue_mask) * 0.08f
            + stipple * (1.0f - tooth_mask) * (1.0f - tongue_mask) * 1.4f
            + saliva_meniscus * 0.65f;
        float bump_scale = 0.00048f * (1.0f - stylize * 0.75f) * cavity_light;
        N = perturb_normal_surface_gradient(world_pos, tbn, oral_height, bump_scale);
    }

    float t_rough_ctrl = clamp(mat.oral_detail.w, 0.0f, 1.0f);
    float tooth_rough = mix(0.24f, 0.06f, enamel_gloss);
    float tongue_rough = mix(0.18f, 0.52f, t_rough_ctrl);
    float meniscus_r = mat.cervical_dentine_meniscus.w;
    float base_rough = mix(mix(mix(0.28f, tooth_rough, is_tooth), tongue_rough, tongue_mask), meniscus_r, saliva_meniscus);
    float roughness = apply_specular_aa(clamp(base_rough, 0.06f, 0.62f), base_n);
    float reflectance = mix(0.36f, 0.56f, cavity_light * wetness);

    MineralizedWetEval ev;
    ev.albedo = col;
    ev.N = N;
    ev.f0 = float3(compute_dielectric_f0(reflectance));
    ev.roughness = roughness;
    ev.wet_coat = clamp(wetness * cavity_light * 0.45f + saliva_meniscus * 0.55f, 0.0f, 0.85f);
    ev.wet_coat_rough = 0.045f;
    ev.thickness = mix(0.38f, 0.58f, is_tooth);
    ev.subsurface_color = mix(float3(0.76f, 0.14f, 0.14f), float3(0.86f, 0.78f, 0.62f), is_tooth) * (0.45f * cavity_light);
    ev.mat_ao = clamp(cavity_light * embrasure_ao, 0.03f, 1.0f);
    return ev;
}

// ============================================================================
// Class 6: ComposableTissue Shared Surface Evaluation (1:1 skin.mat)
// ============================================================================

struct ComposableTissueEval {
    float3 lit_albedo;
    float3 smooth_n;
    float3 world_micro_n;
    float3 coat_n;
    float3 f0;
    float  f90;
    float  aa_rough;
    float  sebum_cc;
    float  sebum_cc_rough;
    float  coat_f0;
    float  coat_f90;
    float  raw_ao;
    float  curvature;
    float  sss_eff;
    float  lut_blend;
    float3 beer_lambert;
    float3 sss_scatter_rgb;
    float  thin_gate;
    float  fuzz_grazing;
    float3 fuzz_tint;
    float3 extra_radiance;
};

#define R3D_EVAL_COMPOSABLE_TISSUE_SURFACE(mat_expr, world_pos, tbn, V, has_aux, meta, color0_in, uv1_in, out_ev)      \
    do {                                                                                                               \
        float4 _rorig = (mat_expr).ref_origin_inv_scale;                                                               \
        float4 _rband = (mat_expr).ref_band_and_flags;                                                                 \
        bool _bilat_sym = (_rband.z > 0.5f);                                                                           \
        bool _cranial_en = (_rband.w > 0.5f);                                                                          \
        float3 _raw_ref = ((has_aux) && (meta).w > 0.5f) ? (meta).xyz : (world_pos);                                   \
        float3 _p_ref = (_raw_ref - _rorig.xyz) * _rorig.w;                                                            \
        float _ax = _bilat_sym ? abs(_p_ref.x) : _p_ref.x;                                                             \
        float _lstrain = ((has_aux) && (meta).w > 1.05f) ? clamp((meta).w - 1.5f, -0.65f, 0.65f) : 0.0f;               \
        float4 _wk = (mat_expr).wrinkles_and_keratin;                                                                  \
        float _comp_strain = clamp(-_lstrain, 0.0f, 0.55f) * _wk.y;                                                    \
        float _stretch_strain = clamp(_lstrain, 0.0f, 0.55f) * _wk.y;                                                  \
        float _is_head = smoothstep(_rband.x, _rband.y, _p_ref.y);                                                     \
        float _is_body = 1.0f - _is_head;                                                                              \
        float4 _masks = (color0_in);                                                                                   \
        float2 _uvb = (uv1_in);                                                                                        \
        float _vasc_base = _masks.r;                                                                                   \
        float _lip_mask = kSpecHasMucosalZone ? (_masks.g * _is_head) : 0.0f;                                          \
        float _jker_mask = _masks.g * _is_body;                                                                        \
        float _trans_mask = _masks.b;                                                                                  \
        float _sebum_zone = _masks.a;                                                                                  \
        float _orb_cav = _uvb.x * _is_head;                                                                            \
        float _orb_dark = clamp(_orb_cav, 0.0f, 0.75f);                                                                \
        float _mouth_occ = clamp(_orb_cav - 0.75f, 0.0f, 1.25f);                                                       \
        float _body_cav_ao = clamp(_uvb.x, 0.0f, 0.45f) * _is_body;                                                    \
        float _nail_field = (kSpecHasLandmarks && _wk.w > 0.5f) ? (clamp(-_uvb.x, 0.0f, 1.0f) * _is_body) : 0.0f;      \
        float _nail_plate = smoothstep(0.46f, 0.54f, _nail_field);                                                     \
        float _nail_t = clamp((-_uvb.y - 0.05f) / 0.95f, 0.0f, 1.0f) * step(0.05f, _nail_field);                       \
        float _cuticle = exp(-pow((_nail_field - 0.465f) / 0.052f, 2.0f)) * smoothstep(0.06f, 0.22f, _nail_field);     \
        float _beard_z = max(_uvb.y, 0.0f) * _is_head;                                                                 \
        float _scalp_z = max(-_uvb.y, 0.0f) * _is_head;                                                                \
        float _palmo = max(_uvb.y, 0.0f) * _is_body * (1.0f - _nail_plate);                                            \
        float _areola_m = 0.0f;                                                                                        \
        float _papilla_m = 0.0f;                                                                                       \
        float _groin_reg = 0.0f;                                                                                       \
        float _groin_ao = 0.0f;                                                                                        \
        float _navel_ao = 0.0f;                                                                                        \
        float4 _rlpos = (mat_expr).radial_landmark_pos_en;                                                             \
        float4 _lmpar = (mat_expr).landmarks_params;                                                                   \
        if (kSpecHasLandmarks) {                                                                                       \
            if (_rlpos.w > 1e-5f) {                                                                                    \
                float3 _nip_l = _rlpos.xyz;                                                                            \
                float3 _nip_r = float3(-_nip_l.x, _nip_l.y, _nip_l.z);                                                 \
                float _arad = max(_lmpar.y, 0.005f);                                                                   \
                float _prad = (_rlpos.w < 0.25f) ? _rlpos.w : (_arad * 0.26f);                                         \
                float _dnip = _bilat_sym                                                                               \
                    ? min(length(_p_ref - _nip_l), length(_p_ref - _nip_r))                                            \
                    : length(_p_ref - _nip_l);                                                                         \
                float _dwarp = _dnip + (noise3d(_p_ref * 230.0f) - 0.5f) * 0.0020f;                                    \
                _areola_m = (1.0f - smoothstep(_arad * 0.70f, _arad * 1.06f, _dwarp)) * _is_body;                      \
                _papilla_m = (1.0f - smoothstep(_prad * 0.72f, _prad * 1.10f, _dnip)) * _is_body;                      \
            }                                                                                                          \
            if (_cranial_en) {                                                                                         \
                _groin_reg = _is_body                                                                                  \
                    * (1.0f - smoothstep(0.012f, 0.036f, _ax))                                                         \
                    * smoothstep(0.008f, 0.025f, _p_ref.y)                                                             \
                    * (1.0f - smoothstep(0.075f, 0.115f, _p_ref.y))                                                    \
                    * smoothstep(-0.025f, 0.005f, _p_ref.z)                                                            \
                    * (1.0f - smoothstep(0.085f, 0.118f, _p_ref.z));                                                   \
                _groin_ao = _groin_reg * (1.0f - smoothstep(0.001f, 0.008f, _ax)) * 0.34f;                             \
            }                                                                                                          \
            if (abs(_lmpar.z) > 1e-5f || abs(_lmpar.w) > 1e-5f) {                                                      \
                _navel_ao = _is_body                                                                                   \
                    * exp(-(pow(_p_ref.x / 0.0044f, 2.0f) + pow((_p_ref.y - _lmpar.z) / 0.0072f, 2.0f)))               \
                    * smoothstep(_lmpar.w - 0.01f, _lmpar.w + 0.01f, _p_ref.z)                                         \
                    * 0.14f;                                                                                           \
            }                                                                                                          \
        }                                                                                                              \
        float4 _pext = (mat_expr).primary_ext_conc;                                                                    \
        float4 _sext = (mat_expr).secondary_ext_warmth;                                                                \
        float4 _sub_opt = (mat_expr).substrate_and_opt_scale;                                                          \
        float4 _perf = (mat_expr).perfusion_ext_density;                                                               \
        float4 _ven = (mat_expr).venous_tint_perf_scale;                                                               \
        float4 _sss_par = (mat_expr).sss_scatter_strength;                                                             \
        float4 _slab = (mat_expr).thin_slab_ext_thick;                                                                 \
        float4 _cextra = (mat_expr).chromophore_extra;                                                                 \
        float4 _mac_coat = (mat_expr).macules_and_coat;                                                                \
        float4 _mff = (mat_expr).mucosal_follicle_fuzz;                                                                \
        float4 _croot = (mat_expr).canopy_root_shadow_rgb;                                                             \
        float4 _csty = (mat_expr).canopy_and_stylize;                                                                  \
        float4 _sc0 = (mat_expr).scar_start_intensity;                                                                 \
        float4 _sc1 = (mat_expr).scar_end_blush;                                                                       \
        float4 _sc_ab = (mat_expr).scar_ab_inv_len_sq;                                                                 \
        float _stylize = _csty.z;                                                                                      \
        float _white_roll = 0.0f;                                                                                      \
        float _wetline = 0.0f;                                                                                         \
        if (kSpecHasMucosalZone) {                                                                                     \
            _white_roll = _is_head                                                                                     \
                * exp(-pow((_lip_mask - 0.16f) / 0.082f, 2.0f))                                                        \
                * (_cranial_en ? (smoothstep(0.7485f, 0.7545f, _p_ref.y) * smoothstep(0.143f, 0.155f, _p_ref.z)) : 1.0f)\
                * (1.0f - _stylize * 0.65f);                                                                           \
            _wetline = _is_head                                                                                        \
                * smoothstep(0.74f, 0.95f, _lip_mask)                                                                  \
                * (_cranial_en                                                                                         \
                    ? (smoothstep(0.147f, 0.157f, _p_ref.z) * clamp(1.0f - abs(_p_ref.y - 0.7505f) / 0.0055f, 0.0f, 1.0f))\
                    : smoothstep(0.82f, 0.98f, _lip_mask));                                                            \
        }                                                                                                              \
        float2 _scar_ev = kSpecHasScar ? eval_composable_scar(_p_ref, _sc0, _sc1.xyz, _sc_ab) : float2(0.0f);          \
        float _scar_m = _scar_ev.x;                                                                                    \
        float _scar_grv = _scar_ev.y;                                                                                  \
        float _detail_keep = (1.0f - _stylize * 0.78f) * (1.0f - _nail_plate);                                         \
        float _mottle = (noise3d(_p_ref * 105.0f) * 0.6f + noise3d(_p_ref * 290.0f) * 0.4f - 0.5f)                     \
            * 0.042f * _detail_keep * (1.0f - _palmo * 0.65f);                                                         \
        float _freck_raw = noise3d(_p_ref * 460.0f) * noise3d(_p_ref * 220.0f + float3(11.2f, 5.7f, 3.4f));            \
        float _freckles = smoothstep(0.36f, 0.56f, _freck_raw)                                                         \
            * _mac_coat.x * 0.24f * (1.0f - _lip_mask) * (1.0f - _palmo) * (1.0f - _areola_m) * _detail_keep;          \
        float _mole = cellular_spot_field_3d(_p_ref, _mac_coat.y * _detail_keep)                                       \
            * 0.42f * (1.0f - _lip_mask) * (1.0f - _palmo) * (1.0f - _scar_m);                                         \
        float3 _vt_field = float3(0.0f);                                                                               \
        float _fine_veins = 0.0f;                                                                                      \
        if (kSpecHasTubularRelief) {                                                                                   \
            R3D_EVAL_TUBULAR_NETWORK((mat_expr), _p_ref, _bilat_sym, _palmo, _nail_plate, _lip_mask, _lstrain, _vt_field);\
            _fine_veins = eval_fine_subdermal_venous_web(_p_ref, _ax, _is_head, _palmo, _nail_plate, _lip_mask, _cextra.y);\
        }                                                                                                              \
        float _vein_m = clamp(max(_vt_field.x, _fine_veins), 0.0f, 1.0f) * _detail_keep;                               \
        float _vein_bump = _vt_field.y * clamp(0.32f + (mat_expr).tubular_params.y * 780.0f, 0.0f, 2.2f) * _detail_keep;\
        float _tend_bump = _vt_field.z * clamp((mat_expr).tubular_meta.x * 1.05f, 0.0f, 1.45f) * _detail_keep;         \
        float4 _czones = (kSpecHasLandmarks && _cranial_en)                                                            \
            ? (eval_cranial_chromatic_zones(_p_ref, _ax, _is_head, _lip_mask, _detail_keep) * (1.0f - _stylize * 0.60f))\
            : float4(0.0f);                                                                                            \
        float4 _bzones = (kSpecHasLandmarks && _cranial_en)                                                            \
            ? (eval_body_biophysical_zones(_p_ref, _ax, _is_body, _palmo, _nail_plate, _detail_keep) * (1.0f - _stylize * 0.65f))\
            : float4(0.0f);                                                                                            \
        float _flush_z = clamp((_vasc_base - 0.20f) * 2.2f, 0.0f, 1.0f) * _is_head;                                    \
        float _jperf = _jker_mask * (1.0f - _palmo) * (_wk.z - 0.55f) * 0.42f;                                         \
        float _sblood = _comp_strain * 0.30f - _stretch_strain * 0.46f;                                                \
        float _vascular = clamp(                                                                                       \
            _vasc_base + _sc1.w * _flush_z * 0.55f + _jperf + _groin_reg * 0.22f                                       \
            + _cuticle * 0.18f + _sblood + _mottle * 1.15f + _bzones.x,                                                \
            0.02f, 1.65f                                                                                               \
        );                                                                                                             \
        float _acral_crease_m = kSpecHasMicroRelief                                                                    \
            ? (eval_acral_anatomical_creases(_p_ref, _ax, _palmo, _cranial_en) * _detail_keep)                         \
            : 0.0f;                                                                                                    \
        float _acral_callus = _palmo * clamp(_jker_mask * (0.72f + 0.28f * _wk.z), 0.0f, 1.0f);                        \
        float _palmo_pigment_eff = _palmo * (0.54f + 0.46f * clamp(_jker_mask, 0.0f, 1.0f));                           \
        float3 _albedo = compute_composable_chromophore_albedo(                                                        \
            _pext.xyz, _sext.xyz, _pext.w, _sext.w, _sub_opt.w, _cextra.x,                                             \
            _sub_opt.xyz, _perf.xyz, _perf.w, _ven.w, _ven.xyz,                                                        \
            _cextra.z, _cextra.w, _slab.w, _lmpar.x, _mff.z, _mff.x,                                                   \
            _vascular * (1.0f - _acral_callus * 0.10f) + _acral_crease_m * 0.025f,                                     \
            _czones, _lip_mask, _white_roll, _wetline,                                                                 \
            _areola_m, _papilla_m, _palmo_pigment_eff, _orb_dark, _beard_z, _scar_m,                                   \
            _vein_m, _tend_bump,                                                                                       \
            _freckles + _mole + _mottle * 0.5f + _bzones.y + _acral_crease_m * (0.008f + 0.018f * _pext.w)             \
        );                                                                                                             \
        if (_bzones.w > 0.005f) {                                                                                      \
            /* Subtle warm oxygenated prominence blush on knees, elbows, ankles, shoulders & knuckles */               \
            float _bmel = 1.0f - pow(max(_pext.w, 0.0f), 0.90f) * 0.65f;                                               \
            _albedo = mix(_albedo, _albedo * float3(1.06f, 0.93f, 0.89f) + float3(0.014f, 0.003f, 0.002f), clamp(_bzones.w * 0.28f * _bmel, 0.0f, 0.24f));\
        }                                                                                                              \
        if (_acral_callus > 0.01f) {                                                                                   \
            /* Warm luminous creamy-ivory stratum corneum Mie translucency over heel & metatarsal calluses */          \
            float _callus_mel = 1.0f - pow(max(_pext.w, 0.0f), 0.85f) * 0.55f;                                         \
            float3 _ker_warm = _albedo * float3(1.10f, 1.04f, 0.90f) + float3(0.044f, 0.030f, 0.014f) * _callus_mel;   \
            _albedo = mix(_albedo, clamp(_ker_warm, float3(0.04f), float3(0.95f)), clamp(_acral_callus * 0.36f, 0.0f, 0.38f));\
        }                                                                                                              \
        /* Stage 8C (Iter 2): Photographic regional plantar differentiation (strictly plantar feet; 0% effect on palms!) */\
        float _is_plantar_foot = _palmo * (1.0f - smoothstep(-0.62f, -0.48f, _p_ref.y));                               \
        if (_is_plantar_foot > 0.01f) {                                                                                \
            float _pf_mel = 1.0f - pow(max(_pext.w, 0.0f), 0.90f) * 0.44f;                                             \
            /* High-perfusion rosy-coral zones: 5 toe pulps, forefoot ball, lateral border & heel rim */               \
            float _pf_rosy = smoothstep(0.28f, 0.47f, _vasc_base) * (1.0f - clamp(_comp_strain * 1.1f, 0.0f, 0.45f));  \
            /* Non-weight-bearing medial longitudinal arch vault: paler translucent creamy ivory */                    \
            float _pf_arch = (1.0f - smoothstep(0.16f, 0.30f, _vasc_base)) * (1.0f - smoothstep(0.08f, 0.36f, _jker_mask));\
            /* Thick central weight-bearing callus core (heel apex / MH1 / MH5): warm golden-ivory keratin */          \
            float _pf_callus_core = smoothstep(0.55f, 0.86f, _jker_mask) * (1.0f - smoothstep(0.24f, 0.42f, _vasc_base));\
            float3 _rose_tgt = _albedo * float3(1.14f, 0.85f, 0.84f) + float3(0.052f, 0.010f, 0.016f) * _pf_mel;       \
            float3 _arch_tgt = _albedo * float3(1.14f, 1.15f, 1.12f) + float3(0.064f, 0.060f, 0.048f) * _pf_mel;       \
            float3 _core_tgt = _albedo * float3(1.13f, 1.08f, 0.92f) + float3(0.056f, 0.045f, 0.016f) * _pf_mel;       \
            _albedo = mix(_albedo, clamp(_rose_tgt, float3(0.04f), float3(0.96f)), clamp(_pf_rosy * _is_plantar_foot * 0.48f, 0.0f, 0.48f));\
            _albedo = mix(_albedo, clamp(_arch_tgt, float3(0.04f), float3(0.96f)), clamp(_pf_arch * _is_plantar_foot * 0.60f, 0.0f, 0.60f));\
            _albedo = mix(_albedo, clamp(_core_tgt, float3(0.04f), float3(0.96f)), clamp(_pf_callus_core * _is_plantar_foot * 0.40f, 0.0f, 0.40f));\
            /* Subtle warm rosy crease shading along digitoplantar & arch lines */                                     \
            float3 _crease_tint = _albedo * float3(1.04f, 0.88f, 0.85f);                                               \
            _albedo = mix(_albedo, _crease_tint, clamp(_acral_crease_m * _is_plantar_foot * 0.24f, 0.0f, 0.24f));      \
        }                                                                                                              \
        if (kSpecHasLandmarks && _nail_plate > 0.003f) {                                                               \
            float _lunula = 1.0f - smoothstep(0.12f, 0.22f, _nail_t);                                                  \
            float _ftip = smoothstep(0.82f, 0.88f, _nail_t);                                                           \
            float _stband = exp(-pow((_nail_t - 0.79f) / 0.042f, 2.0f));                                               \
            float3 _bcap = mix(float3(0.48f, 0.22f, 0.21f), float3(0.21f, 0.10f, 0.095f), pow(max(_pext.w, 0.0f), 0.90f) * 0.80f);\
            float3 _bblood = mix(                                                                                      \
                _albedo * float3(1.05f, 0.94f, 0.97f) + float3(0.022f, 0.012f, 0.014f),                                \
                _bcap,                                                                                                 \
                clamp(0.30f + _perf.w * 0.28f, 0.20f, 0.66f)                                                           \
            );                                                                                                         \
            float3 _lcol = _bblood * float3(1.14f, 1.26f, 1.30f) + float3(0.036f);                                     \
            float3 _fcol = mix(                                                                                        \
                _bblood * float3(1.12f, 1.24f, 1.18f) + float3(0.075f, 0.068f, 0.048f),                                \
                float3(0.50f, 0.43f, 0.34f),                                                                           \
                0.52f * (1.0f - _pext.w * 0.40f)                                                                       \
            );                                                                                                         \
            float _nridge = (noise3d(_p_ref * 1800.0f) - 0.5f) * 0.035f;                                               \
            float3 _nrgb = _bblood * (1.0f + _nridge);                                                                 \
            _nrgb *= mix(float3(1.0f), float3(0.93f, 0.82f, 0.84f), _stband * 0.52f);                                  \
            _nrgb = mix(_nrgb, _lcol, _lunula * 0.50f);                                                                \
            _nrgb = mix(_nrgb, _fcol, _ftip * 0.76f);                                                                  \
            _albedo = mix(_albedo, clamp(_nrgb, float3(0.03f), float3(0.78f)), _nail_plate);                           \
        }                                                                                                              \
        float _dyn_wrinkle = 0.0f;                                                                                     \
        if (kSpecHasMicroRelief) {                                                                                     \
            float _cfurrow = eval_directional_compression_furrows(_p_ref, _ax, _is_head, _palmo, _cranial_en);         \
            float _rcrease = eval_resting_anatomical_creases(_p_ref, _ax, _is_head, _palmo, _wk.x, _cranial_en) * _detail_keep;\
            float _hw_drive = (max(_comp_strain - 0.025f, 0.0f) * 2.8f + _wk.x * 0.28f) * _is_head;                    \
            float _bflex = max(_jker_mask * 0.85f, smoothstep(0.45f, 0.51f, _ax));                                     \
            float _bw_drive = (max(_comp_strain - 0.065f, 0.0f) * 2.2f * _bflex + max(_comp_strain - 0.13f, 0.0f) * 1.35f) * _is_body;\
            _dyn_wrinkle = (_cfurrow * (_hw_drive + _bw_drive) * _detail_keep) + _rcrease;                             \
        }                                                                                                              \
        float _wrinkle_ao = 1.0f - clamp(_dyn_wrinkle * mix(0.22f, 0.16f, _palmo), 0.0f, 0.32f);                       \
        float _canopy_sh = 0.0f;                                                                                       \
        if (_csty.x > 0.01f && _p_ref.y > 0.705f) {                                                                    \
            float _fline = 0.842f - _csty.y * 0.044f + 0.016f * smoothstep(0.03f, 0.075f, _ax);                        \
            float _fpen = smoothstep(_fline - 0.026f, _fline + 0.018f, _p_ref.y)                                       \
                * smoothstep(0.02f, 0.11f, _p_ref.z) * (1.0f - _scalp_z * 0.75f);                                      \
            float _open = (1.0f - smoothstep(-0.015f, 0.042f, _p_ref.z))                                               \
                * smoothstep(0.715f, 0.775f - _csty.y * 0.030f, _p_ref.y) * (0.30f + 0.55f * _csty.y);                 \
            _canopy_sh = clamp(max(_fpen * 0.42f, _open * 0.38f) * _csty.x, 0.0f, 0.48f);                              \
        }                                                                                                              \
        float _extra_ao = clamp(_groin_ao + _navel_ao + _cuticle * 0.24f, 0.0f, 0.65f);                                \
        float _cav_atten = (1.0f - smoothstep(0.0f, 0.9f, _mouth_occ) * 0.88f)                                         \
            * (1.0f - _body_cav_ao) * (1.0f - _extra_ao) * _wrinkle_ao;                                                \
        float _scalp_cov = clamp(_scalp_z * _croot.x, 0.0f, 0.95f);                                                    \
        float3 _sroot_tint = mix(float3(1.0f), _croot.yzw * 0.85f + float3(0.12f), _scalp_cov * 0.82f);                \
        float3 _can_tint = mix(float3(1.0f), float3(0.62f, 0.56f, 0.54f), _canopy_sh);                                 \
        _albedo = _albedo * _sroot_tint * _can_tint * _cav_atten;                                                      \
        float3 _smooth_n = (tbn)[2];                                                                                   \
        float3 _micro_n = _smooth_n;                                                                                   \
        float3 _spot_alb_mul = float3(1.0f);                                                                           \
        float _spot_bump = 0.0f;                                                                                       \
        float _spot_rdelta = 0.0f;                                                                                     \
        float3 _spot_extra_rad = float3(0.0f);                                                                         \
        if (kSpecHasLocalizedSpots) {                                                                                  \
            uint _sp_cnt = min(uint((mat_expr).spot_meta.x + 0.5f), 32u);                                              \
            for (uint _li = 0u; _li < _sp_cnt; ++_li) {                                                                \
                eval_localized_spot_fragment_step(                                                                     \
                    (mat_expr).localized_spots[_li], _raw_ref, _smooth_n,                                              \
                    _spot_alb_mul, _spot_bump, _spot_rdelta, _spot_extra_rad                                           \
                );                                                                                                     \
            }                                                                                                          \
            _albedo *= _spot_alb_mul;                                                                                  \
        }                                                                                                              \
        float _pores_pri = 1.0f;                                                                                       \
        float _tension_relax = 1.0f - clamp(_stretch_strain * 1.85f, 0.0f, 0.65f);                                     \
        float _dp_micro = length(r3d_fwidth(_p_ref));                                                                  \
        float _micro_vis = 1.0f / (1.0f + (_dp_micro * 2400.0f) * (_dp_micro * 2400.0f) * 1.10f);                      \
        float _palmo_ridge_vis = 1.0f / (1.0f + (_dp_micro * 8500.0f) * (_dp_micro * 8500.0f) * 0.90f);                \
        if (kSpecHasMicroRelief) {                                                                                     \
            /* Band-limited concave follicular pore ostia craters (prominent on T-zone/face/upper trunk, finer on limbs) */\
            float _pore_v1 = voronoi_cells_3d(_p_ref, 1080.0f);                                                        \
            float _pore_v2 = voronoi_cells_3d(_p_ref * float3(1.12f, 0.94f, 1.06f) + float3(0.37f, 0.19f, 0.51f), 2150.0f);\
            _pores_pri = _pore_v1;                                                                                     \
            float _pore_crater = -(pow(clamp(1.0f - _pore_v1, 0.0f, 1.0f), 2.35f) * 0.78f                              \
                + pow(clamp(1.0f - _pore_v2, 0.0f, 1.0f), 2.50f) * 0.32f) * _micro_vis;                                \
            float _aniso_m = eval_anisotropic_micro_skin(_p_ref, _palmo, _is_head, _cranial_en);                       \
            float _lip_ln = kSpecHasMucosalZone                                                                        \
                ? ((sin(_p_ref.x * 1650.0f + noise3d(_p_ref * 250.0f) * 3.5f) * 0.5f + 0.5f) * (1.0f - _wetline * 0.65f))\
                : 0.0f;                                                                                                \
            float _fwrink = (noise3d(_p_ref * 420.0f) - 0.5f) * _micro_vis;                                            \
            float _montg = kSpecHasLandmarks                                                                           \
                ? ((1.0f - voronoi_cells_3d(_p_ref + float3(0.13f, 0.27f, 0.07f), 420.0f)) * _areola_m)                \
                : 0.0f;                                                                                                \
            float _nlong = sin((_p_ref.x + _p_ref.z) * 2600.0f) * 0.5f + 0.5f;                                         \
            float _pzone_eff = clamp(_sebum_zone * 1.15f + 0.14f, 0.0f, 1.0f) * (1.0f - _lip_mask)                     \
                * (1.0f - _palmo) * (1.0f - _scar_m * 0.95f) * (1.0f - _areola_m * 0.65f)                              \
                * (1.0f - _nail_plate) * _tension_relax;                                                               \
            float _sheight = (_pore_crater * 0.92f * _pzone_eff)                                                       \
                + _aniso_m * mix(0.46f + 0.16f * _wk.x, 0.72f + 0.18f * _acral_callus, _palmo)                         \
                    * (1.0f - _lip_mask) * (1.0f - _nail_plate) * _tension_relax                                       \
                + _lip_ln * _lip_mask * 0.58f                                                                          \
                + _white_roll * 0.42f                                                                                  \
                + _fwrink * (_wk.x * 0.52f + _jker_mask * (1.0f - _palmo) * _wk.z * 0.26f) * (1.0f - _nail_plate)      \
                + _montg * 0.42f                                                                                       \
                + _vein_bump * 2.85f                                                                                   \
                + _tend_bump * 2.15f                                                                                   \
                + _fine_veins * 0.28f                                                                                  \
                + _nlong * _nail_plate * 0.08f                                                                         \
                + _spot_bump                                                                                           \
                - _cuticle * 0.95f                                                                                     \
                - _dyn_wrinkle * mix(1.45f, 1.55f, _palmo)                                                             \
                - _scar_grv * 1.75f;                                                                                   \
            float _fover = max(                                                                                        \
                max(_scar_m, max(_areola_m * 0.6f, max(_white_roll, _palmo * 0.85f))),                                 \
                max(max(_cuticle, clamp(_dyn_wrinkle, 0.0f, 1.0f)), max(max(_vein_bump, _tend_bump), clamp(_spot_bump, 0.0f, 1.0f))) \
            );                                                                                                         \
            float _bboost = mix(_mac_coat.w, max(_mac_coat.w, 1.0f), _fover);                                          \
            float _bscale = 0.00056f * _bboost * (1.0f - _stylize * 0.78f) * _cav_atten;                               \
            _micro_n = perturb_normal_surface_gradient((world_pos), (tbn), _sheight, _bscale);                         \
        }                                                                                                              \
        /* Stage 8: Toksvig/LEAN distance-filtered micro-slope variance -> perceptual roughness conservation */        \
        float _toksvig_skin_r2 = (1.0f - _micro_vis) * (0.045f + 0.028f * _mac_coat.w + 0.025f * _wk.x)                \
            * (1.0f - _lip_mask) * (1.0f - _nail_plate) * (1.0f - _palmo) * _detail_keep * _tension_relax;             \
        float _toksvig_palmo_r2 = (1.0f - _palmo_ridge_vis) * mix(0.032f, 0.018f, _acral_callus)                       \
            * _palmo * (1.0f - _nail_plate) * _detail_keep;                                                            \
        float _sebum_ctrl = clamp(_mac_coat.z, 0.0f, 1.0f);                                                            \
        float _pore_rmod = (1.0f - _pores_pri) * 0.075f * _mac_coat.w * _detail_keep * _tension_relax * (1.0f - _palmo);\
        /* Non-glabrous dry/moist/oily primary roughness: clearly separated across sebum [0..1] + regional body variation */\
        float _skin_sebum_eff = _sebum_ctrl * clamp(_sebum_zone * 1.15f + _sebum_ctrl * 0.26f, 0.0f, 1.0f);            \
        float _dry_base_r = mix(0.65f, 0.56f, _is_head) + _wk.x * 0.09f;                                               \
        float _oily_base_r = mix(0.42f, 0.34f, _is_head) + _wk.x * 0.05f;                                              \
        float _non_glab_r = mix(_dry_base_r, _oily_base_r, _skin_sebum_eff)                                            \
            + _pore_rmod + _bzones.z + _jker_mask * (1.0f - _palmo) * 0.14f * _wk.z                                    \
            - _stretch_strain * 0.06f + _dyn_wrinkle * 0.05f + _spot_rdelta;                                           \
        /* Stage 8B Glabrous palms & soles: velvety micro-matte keratin (`0.58..0.67`, ZERO waxy candle glaze!) */     \
        float _pulp_vasc_01 = smoothstep(0.36f, 0.48f, _vasc_base);                                                    \
        float _glabrous_r = mix(0.67f, 0.57f, clamp(_acral_callus * 0.75f + _pulp_vasc_01 * 0.45f, 0.0f, 1.0f))        \
            - _sebum_ctrl * 0.06f + _wk.x * 0.06f + _dyn_wrinkle * 0.06f + _spot_rdelta;                               \
        float _brough = mix(_non_glab_r, _glabrous_r, _palmo);                                                         \
        _brough = sqrt(clamp(_brough * _brough + _toksvig_skin_r2 + _toksvig_palmo_r2, 0.01f, 0.94f));                 \
        _brough = mix(_brough, 0.42f, _areola_m * 0.45f);                                                              \
        _brough = mix(_brough, 0.26f, _scar_m * 0.65f);                                                                \
        float _lrough = mix(mix(0.42f, 0.17f, _mff.y), 0.080f, _wetline);                                              \
        float _frough = mix(_brough, _lrough, _lip_mask);                                                              \
        _frough = mix(_frough, 0.135f, _nail_plate);                                                                   \
        float _crough = clamp(mix(_frough, 0.62f, _stylize * 0.45f), 0.08f, 0.95f);                                    \
        float _aa_rough = apply_specular_aa(_crough, _smooth_n);                                                       \
        float _slobe_w = 0.0f;                                                                                         \
        float _slobe_r = 0.34f;                                                                                        \
        float _coat_conform = 0.78f;                                                                                   \
        float _coat_f0 = 0.030f;                                                                                       \
        if (kSpecHasClearcoat) {                                                                                       \
            /* Non-linear hydrolipidic sebum lobe: dry (`<0.10`) = 0.00; natural (`~0.34..0.48`) = subtle T-zone & upper chest; */\
            /* oily (`>0.80`) = rich unmistakable dewy specular lobe across face and seborrhoeic body! */              \
            float _sebum_curve = pow(max(_sebum_ctrl - 0.06f, 0.0f) / 0.94f, 1.45f);                                   \
            float _skin_lobe = _sebum_curve * clamp(_sebum_zone * 0.56f + _sebum_curve * 0.34f, 0.0f, 0.82f)           \
                * (1.0f - _palmo) * (1.0f - _jker_mask * 0.60f) * (1.0f - clamp(_bzones.z * 5.0f, 0.0f, 0.55f));       \
            /* Stage 8B: Subtle non-waxy glabrous keratin satin (65% reduced vs Stage 8 to kill waxy sole sheen!) */  \
            float _glabrous_eccrine = _palmo * (0.012f + 0.026f * _acral_callus + 0.022f * _pulp_vasc_01)              \
                * (0.55f + 0.75f * _sebum_ctrl);                                                                       \
            _slobe_w = clamp(                                                                                          \
                _skin_lobe                                                                                             \
                    + _glabrous_eccrine                                                                                \
                    + _lip_mask * (_mff.y * 0.46f + _wetline * 0.44f)                                                  \
                    + _white_roll * 0.14f                                                                              \
                    + _vein_bump * 0.08f                                                                               \
                    + _scar_m * 0.18f,                                                                                 \
                0.0f, 0.78f                                                                                            \
            ) * (1.0f - _stylize * 0.65f)                                                                              \
              * (1.0f - _scalp_cov * 0.92f)                                                                            \
              * _cav_atten;                                                                                            \
            _slobe_w = mix(_slobe_w, 0.72f * (1.0f - _stylize * 0.45f), _nail_plate);                                  \
            /* Broad organic lobe2 roughness (NO plastic clearcoat on normal skin or resting soles!) */                \
            float _skin_cc_r = mix(0.42f, 0.21f, _sebum_curve) + (1.0f - _is_head) * 0.06f * (1.0f - _sebum_curve);    \
            float _glab_cc_r = mix(0.46f, 0.38f, clamp(_acral_callus * 0.7f + _pulp_vasc_01 * 0.5f, 0.0f, 1.0f));      \
            float _base_cc_r = mix(_skin_cc_r, _glab_cc_r, _palmo);                                                    \
            _base_cc_r = sqrt(clamp(_base_cc_r * _base_cc_r + (_toksvig_skin_r2 + _toksvig_palmo_r2) * 0.85f, 0.015f, 0.68f));\
            _slobe_r = mix(                                                                                            \
                mix(_base_cc_r, mix(0.18f, 0.085f, _wetline), _lip_mask),                                              \
                0.055f,                                                                                                \
                _nail_plate                                                                                            \
            );                                                                                                         \
            _coat_conform = mix(0.84f, 0.44f, clamp(_sebum_curve * 1.15f, 0.0f, 1.0f));                                \
            _coat_conform = mix(_coat_conform, 0.86f, _palmo);                                                         \
            _coat_conform = mix(_coat_conform, mix(0.32f, 0.10f, _wetline), _lip_mask);                                \
            _coat_conform = mix(_coat_conform, 0.04f, _nail_plate);                                                    \
            _coat_f0 = mix(mix(0.028f, 0.036f, _sebum_curve), 0.042f, max(_nail_plate, _wetline * 0.75f));             \
        }                                                                                                              \
        /* Calibrated stratum corneum IOR 1.38..1.42 (`F0 ≈ 0.025..0.031`, nails `0.044`) */                           \
        float _refl = mix(mix(0.38f, 0.43f, clamp(_slobe_w + _acral_callus * 0.12f, 0.0f, 1.0f)), 0.525f, _nail_plate);\
        /* Stage 8B: Rough-surface corneocyte & vellus grazing Fresnel micro-occlusion (`f90`, `coat_f90`): */         \
        /* prevents unbroken white plastic rim-glare bands on cylindrical limbs while keeping on-axis oil/nails crisp! */\
        float _f90 = mix(clamp(1.04f - _aa_rough * 0.86f, 0.18f, 0.90f), 1.0f, max(_nail_plate, _wetline));            \
        float _coat_f90 = mix(clamp(1.02f - _slobe_r * 1.15f, 0.20f, 0.88f), 1.0f, max(_nail_plate, _wetline));        \
        /* Stage 8B (Iter 2): Balanced palmoplantar keratin SSS damping (`_thick_k = 0.42..0.76`) eliminates */        \
        /* rusty orange-brown heel/thenar terminator blotches while keeping warm living depth in pulps & pads! */      \
        float _thin_z = clamp(_trans_mask * (1.0f - _jker_mask * 0.65f) * (1.0f - _palmo * 0.82f) + _palmo * _pulp_vasc_01 * 0.14f, 0.0f, 1.0f);\
        float _thick_k = clamp(_jker_mask * (1.0f - _palmo) * 0.72f + _palmo * (0.42f + 0.36f * _acral_callus) + _nail_plate * 0.75f, 0.0f, 1.0f);\
        float _sss_eff = kSpecHasSubsurface                                                                            \
            ? clamp(_sss_par.w * (1.0f - _thick_k * 0.64f) / max(sqrt(max(_slab.w, 0.05f)), 0.45f), 0.0f, 1.35f)       \
            : 0.0f;                                                                                                    \
        float _raw_ao = clamp(                                                                                         \
            _cav_atten * (1.0f - _orb_dark * 0.18f) * (1.0f - _scalp_cov * 0.68f) * (1.0f - _canopy_sh * 0.75f),       \
            0.08f, 1.0f                                                                                                \
        );                                                                                                             \
        float _dn_len = length(r3d_fwidth(_smooth_n));                                                                 \
        float _dp_len = max(length(r3d_fwidth(world_pos)), 1e-4f);                                                     \
        float _curv = clamp((_dn_len / _dp_len) * 0.0095f, 0.0f, 1.0f);                                                \
        float _sel_w = clamp((mat_expr).light_hint_highlight.w, 0.0f, 1.0f);                                           \
        float3 _lit_alb = (_sel_w > 0.001f) ? mix(_albedo, float3(0.92f, 0.16f, 0.14f), _sel_w * 0.45f) : _albedo;     \
        float3 _extra_rad = (_sel_w > 0.001f) ? (float3(0.92f, 0.16f, 0.14f) * (_sel_w * 0.22f)) : float3(0.0f);       \
        if (kSpecHasLocalizedSpots) {                                                                                  \
            _extra_rad += _spot_extra_rad;                                                                             \
            eval_tissue_region_highlight((mat_expr).region_highlight, _raw_ref, _lit_alb, _extra_rad);                 \
        }                                                                                                              \
        float _thick_m = mix(0.028f, 0.0042f, _thin_z) * clamp(_slab.w, 0.35f, 2.0f);                                  \
        float _ndotv = clamp(dot(_micro_n, (V)), 0.0f, 1.0f);                                                          \
        float _fmask = (1.0f - _lip_mask) * (1.0f - _palmo) * (1.0f - _scar_m)                                         \
            * (1.0f - _papilla_m) * (1.0f - _nail_plate) * (1.0f - _scalp_cov * 0.85f);                                \
        float3 _coat_n = safe_norm3(mix(_smooth_n, _micro_n, _coat_conform), _smooth_n);                               \
        (out_ev).lit_albedo = _lit_alb;                                                                                \
        (out_ev).smooth_n = _smooth_n;                                                                                 \
        (out_ev).world_micro_n = _micro_n;                                                                             \
        (out_ev).coat_n = _coat_n;                                                                                     \
        (out_ev).f0 = float3(compute_dielectric_f0(_refl));                                                            \
        (out_ev).f90 = _f90;                                                                                           \
        (out_ev).aa_rough = _aa_rough;                                                                                 \
        (out_ev).sebum_cc = clamp(_slobe_w * 0.62f, 0.0f, 0.78f);                                                      \
        (out_ev).sebum_cc_rough = clamp(apply_specular_aa(max(_slobe_r, 0.06f), _coat_n), 0.06f, 0.58f);               \
        (out_ev).coat_f0 = _coat_f0;                                                                                   \
        (out_ev).coat_f90 = _coat_f90;                                                                                 \
        (out_ev).raw_ao = _raw_ao;                                                                                     \
        (out_ev).curvature = _curv;                                                                                    \
        (out_ev).sss_eff = _sss_eff;                                                                                   \
        (out_ev).lut_blend = clamp(_sss_eff * (1.0f - _nail_plate * 0.85f), 0.0f, 1.0f);                               \
        (out_ev).beer_lambert = exp(-_slab.xyz * _thick_m);                                                            \
        (out_ev).sss_scatter_rgb = _sss_par.xyz;                                                                       \
        (out_ev).thin_gate = kSpecHasSubsurface ? (_thin_z * _thin_z) : 0.0f;                                          \
        (out_ev).fuzz_grazing = kSpecHasSubsurface                                                                     \
            ? (pow(max(1.0f - _ndotv, 0.0f), 4.2f) * clamp(_mff.w, 0.0f, 1.5f) * 0.095f * _fmask * (1.0f - _stylize * 0.5f))\
            : 0.0f;                                                                                                    \
        (out_ev).fuzz_tint = mix(float3(0.95f, 0.88f, 0.80f), _lit_alb + float3(0.12f), 0.45f);                        \
        (out_ev).extra_radiance = _extra_rad;                                                                          \
    } while (false)

#endif // PRIMAT_RENDER3D_COMPOSITIONAL_SHARED_H
