#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(std430, set = 1, binding = 4) readonly buffer MaterialsBlock {
    GpuStandardMaterial u_materials[];
};

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec3 v_world_tangent;
layout(location = 3) in vec3 v_world_bitangent;
layout(location = 4) in vec4 v_color0;
layout(location = 5) in vec2 v_uv0;
layout(location = 6) in vec2 v_uv1;
layout(location = 7) in vec4 v_aux0;
layout(location = 8) in vec4 v_aux1;

layout(location = 0) out vec4 out_color;

void main() {
    GpuStandardMaterial mat = u_materials[u_part.material_index_flags.x];
    uint tex_flags = r3d_as_uint(mat.clearcoat_and_flags.w);
    uint frame_flags = u_frame.light_count_shadow_count_debug_mode_flags.w;
    uint part_flags = u_part.light_slice_and_ids.w;

    vec4 base_col = mat.base_color;
    if ((tex_flags & kStdTexFlagUseVertexColor) != 0u) {
        base_col *= v_color0;
    }
    if (kSpecHasAlbedoTex && (tex_flags & kStdTexFlagAlbedo) != 0u) {
        base_col *= R3D_SAMPLE_2D(u_albedo_tex, u_linear_repeat, v_uv0);
    }

    float a2c_coverage = 1.0;
    if (kSpecAlphaMasked) {
        float alpha_cutoff = mat.clearcoat_and_flags.z;
        bool use_a2c = ((part_flags & kPartFlagAlphaToCoverage) != 0u) && ((frame_flags & kFrameFlagMSAAActive) != 0u);
        if (alpha_cutoff > 0.001) {
            if (use_a2c) {
                a2c_coverage = clamp((base_col.a - alpha_cutoff) / max(r3d_fwidth(base_col.a), 1e-4) + 0.5, 0.0, 1.0);
                if (a2c_coverage <= 1e-3) {
                    r3d_discard();
                }
            } else if (base_col.a < alpha_cutoff) {
                r3d_discard();
            }
        }
    }

    mat3 tbn = reconstruct_tbn_vectors(v_world_normal, v_world_tangent, v_world_bitangent, gl_FrontFacing);
    vec3 geo_n = tbn[2];
    vec3 N = geo_n;
    if (kSpecHasNormalTex && (tex_flags & kStdTexFlagNormal) != 0u) {
        vec3 n_ts = R3D_SAMPLE_2D(u_normal_tex, u_linear_repeat, v_uv0).xyz * 2.0 - 1.0;
        N = safe_norm3(tbn * n_ts, geo_n);
    }

    float roughness = clamp(mat.surface_params.x, 0.04, 1.0);
    float metallic = clamp(mat.surface_params.y, 0.0, 1.0);
    float reflectance = clamp(mat.surface_params.z, 0.0, 1.0);
    float mat_ao = 1.0;
    if (kSpecHasOrmTex && (tex_flags & kStdTexFlagORM) != 0u) {
        vec3 orm = R3D_SAMPLE_2D(u_orm_tex, u_linear_repeat, v_uv0).rgb;
        mat_ao = mix(1.0, orm.r, clamp(mat.surface_params.w, 0.0, 1.0));
        roughness = clamp(roughness * orm.g, 0.04, 1.0);
        metallic = clamp(metallic * orm.b, 0.0, 1.0);
    }

    float aa_rough = apply_specular_aa(roughness, geo_n);
    float clearcoat = kSpecHasClearcoat ? clamp(mat.clearcoat_and_flags.x, 0.0, 1.0) : 0.0;
    float clearcoat_rough = clamp(mat.clearcoat_and_flags.y, 0.04, 1.0);

    vec3 V = camera_view_dir_world(u_frame, v_world_pos);
    vec3 f0 = mix(vec3(compute_dielectric_f0(reflectance)), base_col.rgb, metallic);

    ScreenAuxSample saux = sample_screen_aux(u_frame, u_screen_ao_tex, u_linear_clamp, gl_FragCoord.xy, N);
    float combined_ao = min(mat_ao, saux.screen_ao);

    vec2 dfg;
    vec3 energy_comp;
    IblResult ibl = evaluate_ibl(
        u_frame, u_ibl_cube, u_dfg_lut, u_linear_clamp,
        N, V, saux.diffuse_normal, base_col.rgb, f0, metallic, aa_rough,
        combined_ao, clearcoat, clearcoat_rough, dfg, energy_comp
    );

    float pre_exposure = u_frame.env_params.z;
    bool recv_shadows = (u_part.material_index_flags.w != 0u);
    int key_shadow_idx = (u_frame.key_light_dir_shadow.w >= -0.25) ? int(u_frame.key_light_dir_shadow.w + 0.5) : -1;

    vec3 direct_total = vec3(0.0);
    float key_shadow_vis = 1.0;
    uint light_count = get_active_light_count_vk();

    for (uint i = 0u; i < light_count; ++i) {
        uint lidx = get_active_light_index_vk(i);
        GpuLight light = u_lights[lidx];
        LightSample ls = evaluate_light(light, v_world_pos, pre_exposure);
        if (max(ls.illuminance.r, max(ls.illuminance.g, ls.illuminance.b)) <= 1e-6) {
            continue;
        }
        float vis = 1.0;
        if (recv_shadows && ls.shadow_idx >= 0) {
            vis = eval_shadow_vis_vk(ls.shadow_idx, v_world_pos, geo_n, ls.L, light.shadow_bias_normal_penumbra.z, gl_FragCoord.xy);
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

    vec3 emissive = mat.emissive_color.rgb * mix(1.0, pre_exposure, clamp(mat.emissive_color.w, 0.0, 1.0));
    if (kSpecHasEmissiveTex && (tex_flags & kStdTexFlagEmissive) != 0u) {
        emissive *= R3D_SAMPLE_2D(u_emissive_tex, u_linear_repeat, v_uv0).rgb;
    }
    vec3 indirect_total = ibl.diffuse + ibl.specular;
    vec3 final_rgb = direct_total + indirect_total + emissive;

    uint debug_mode = u_frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth) {
        final_rgb = eval_linear_depth_vis(u_frame, v_world_pos);
    } else if (debug_mode != kDebugViewFinal) {
        final_rgb = apply_debug_view_mode(
            debug_mode, final_rgb, base_col.rgb, N, aa_rough, metallic,
            combined_ao, direct_total, indirect_total, key_shadow_vis, vec3(0.0)
        );
    }

    if ((part_flags & kPartFlagTransparent) != 0u) {
        float a = clamp(base_col.a, 0.0, 1.0);
        out_color = vec4(final_rgb * a, a);
        return;
    }
    out_color = vec4(final_rgb, a2c_coverage);
}
