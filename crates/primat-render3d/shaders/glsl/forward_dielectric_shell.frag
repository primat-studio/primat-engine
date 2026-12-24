#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(std430, set = 1, binding = 4) readonly buffer MaterialsBlock {
    GpuDielectricShellMaterial u_materials[];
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
    if (u_frame.light_count_shadow_count_debug_mode_flags.z != kDebugViewFinal) {
        r3d_discard();
    }

    GpuDielectricShellMaterial mat = u_materials[u_part.material_index_flags.x];
    uint shell_mode = uint(mat.tint_and_mode.w + 0.5);

    vec3 N = safe_norm3(v_world_normal, vec3(0.0, 0.0, 1.0));
    if (!gl_FrontFacing) {
        N = -N;
    }
    vec3 V = camera_view_dir_world(u_frame, v_world_pos);
    float ndotv = clamp(dot(N, V), 0.0, 1.0);
    float om = 1.0 - ndotv;

    float f0_ior = mat.fresnel_and_opacity.x;
    float om2 = om * om;
    float fresnel = f0_ior + (1.0 - f0_ior) * (om2 * om2 * om);

    float min_op = clamp(mat.fresnel_and_opacity.z, 0.0, 1.0);
    float max_op = clamp(mat.fresnel_and_opacity.w, min_op, 1.0);
    vec3 tint = mat.tint_and_mode.rgb;
    float tint_peak = max(tint.r, max(tint.g, tint.b));

    vec3 albedo;
    float base_alpha;
    float final_alpha;
    float roughness = clamp(mat.optical_params.y, 0.005, 1.0);
    float reflectance = sqrt(clamp(f0_ior / 0.16, 0.04, 1.0));
    float clearcoat = kSpecHasClearcoat ? clamp(mat.optical_params.z, 0.0, 1.0) : 0.0;
    float clearcoat_rough = clamp(mat.optical_params.w, 0.005, 1.0);
    vec3 emissive = vec3(0.0);
    vec3 spec_tint = (tint_peak > 1e-4) ? tint : vec3(1.0);

    if (shell_mode == kShellModeLiquidMeniscus) {
        float fresnel3 = om * om * om;
        if (kSpecHasMucosalZone && mat.mucosal_params.w > 0.5) {
            float is_caruncle = clamp(v_uv1.x, 0.0, 1.0);
            spec_tint = vec3(1.0);
            if (is_caruncle > 0.5) {
                float gland_tex = noise2d(v_uv0 * 24.0);
                albedo = mix(v_color0.rgb * 0.90, v_color0.rgb * 1.18 + mat.mucosal_shift_refl.xyz, gland_tex);
                base_alpha = clamp(v_color0.a, 0.0, 0.96);
                final_alpha = base_alpha;
                roughness = mat.mucosal_params.x;
                clearcoat = kSpecHasClearcoat ? mat.mucosal_params.y : 0.0;
                clearcoat_rough = mat.mucosal_params.z;
                reflectance = mat.mucosal_shift_refl.w;
            } else {
                float base_a = clamp(v_color0.a, min_op, 0.25);
                base_alpha = clamp(base_a * 0.55 + 0.30 * fresnel3, min_op, max_op);
                final_alpha = base_alpha;
                albedo = tint;
                reflectance = max(reflectance, 0.78);
            }
        } else {
            base_alpha = clamp(min_op + 0.32 * fresnel3, min_op, max_op);
            final_alpha = base_alpha;
            albedo = tint;
            reflectance = max(reflectance, 0.72);
        }
    } else if (kSpecHasAreaCatchlights) {
        vec4 catchlight = eval_composable_area_catchlights(N, V, v_uv0, mat);
        base_alpha = clamp(fresnel * 0.85, min_op, min(max_op, 0.22));
        final_alpha = clamp(base_alpha + catchlight.a, min_op, max_op);
        albedo = (tint_peak > 1e-4) ? ((vec3(1.0) - tint) * 0.05) : vec3(0.0);
        emissive = clamp(catchlight.rgb, vec3(0.0), vec3(1.35));
    } else {
        vec4 hl = eval_area_softbox_highlight(
            N, V, mat.highlight_dir_intensity.xyz, clamp(mat.highlight_dir_intensity.w, 0.0, 2.0)
        );
        base_alpha = clamp(fresnel * 0.85, min_op, min(max_op, 0.25));
        final_alpha = clamp(base_alpha + hl.a, min_op, max_op);
        albedo = (tint_peak > 1e-4) ? ((vec3(1.0) - tint) * 0.05) : vec3(0.0);
        emissive = clamp(hl.rgb, vec3(0.0), vec3(1.35));
    }

    float aa_rough = apply_specular_aa(roughness, N);
    vec3 f0 = vec3(compute_dielectric_f0(reflectance));

    vec2 dfg;
    vec3 energy_comp;
    IblResult ibl = evaluate_ibl(
        u_frame, u_ibl_cube, u_dfg_lut, u_linear_clamp,
        N, V, N, albedo, f0, 0.0, aa_rough,
        1.0, clearcoat, clearcoat_rough, dfg, energy_comp
    );

    float pre_exposure = u_frame.env_params.z;
    vec3 direct_diff = vec3(0.0);
    vec3 direct_spec = vec3(0.0);
    vec3 incident_illum_sum = vec3(0.0);
    uint light_count = get_active_light_count_vk();

    for (uint i = 0u; i < light_count; ++i) {
        uint lidx = get_active_light_index_vk(i);
        GpuLight light = u_lights[lidx];
        LightSample ls = evaluate_light(light, v_world_pos, pre_exposure);
        if (max(ls.illuminance.r, max(ls.illuminance.g, ls.illuminance.b)) <= 1e-6) {
            continue;
        }
        incident_illum_sum += ls.illuminance * max(dot(N, ls.L), 0.0);
        SurfaceShadingResult brdf = evaluate_direct_pbr(
            N, V, ls.L, albedo, f0, 0.0, aa_rough,
            energy_comp, clearcoat, clearcoat_rough, ls.illuminance
        );
        direct_diff += brdf.diffuse;
        direct_spec += brdf.specular;
    }

    float scene_light_scale = clamp(
        luminance_rec709(incident_illum_sum) * 0.34 + u_frame.env_params.x * pre_exposure * 1.15,
        0.0,
        1.85
    );
    float spec_weight = (shell_mode == kShellModeLiquidMeniscus)
        ? clamp(0.35 + 0.65 * final_alpha, 0.0, 1.0)
        : 1.0;
    vec3 premul_rgb = (direct_diff + ibl.diffuse) * base_alpha
        + (direct_spec + ibl.specular) * spec_weight * spec_tint
        + emissive * scene_light_scale;

    out_color = vec4(premul_rgb, final_alpha);
}
