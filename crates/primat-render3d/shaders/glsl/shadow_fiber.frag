#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(push_constant) uniform ShadowPush {
    ShadowPassUniforms shadow_pass;
} u_pc;

layout(std430, set = 1, binding = 4) readonly buffer MaterialsBlock {
    GpuFiberMaterial u_materials[];
};

layout(location = 0) in vec4 v_color0;
layout(location = 1) in vec2 v_uv0;
layout(location = 2) in vec2 v_uv1;
layout(location = 3) in vec3 v_cov_diam;

void main() {
    GpuFiberMaterial mat = u_materials[u_part.material_index_flags.x];
    float stylize = clamp(mat.hair_params.w, 0.0, 1.0);
    float u_across = clamp(v_uv0.x, 0.0, 1.0);
    float v_along = clamp(v_uv0.y, 0.0, 1.0);
    float raw_tag = max(v_uv1.y, 0.0);
    int profile_id = int(floor(raw_tag + 1e-4));

    if (profile_id == 13 || profile_id == 12) {
        r3d_discard();
    }

    if (profile_id >= 10) {
        float cov = eval_cylindrical_fiber_coverage(
            u_across, v_along, v_cov_diam.x, v_cov_diam.y, profile_id, stylize, v_cov_diam.z
        );
        float mean_T = clamp(dot(v_color0.rgb, vec3(0.3333)), 0.0, 1.0);
        float strand_opacity = clamp(cov * (1.0 - 0.68 * mean_T) * 1.15, 0.0, 1.0);
        float ign = fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(0.06711056, 0.00583715))));
        if (strand_opacity < mix(0.14, 0.92, ign)) {
            r3d_discard();
        }
        return;
    }

    float cutoff = (u_pc.shadow_pass.params.x > 0.001) ? u_pc.shadow_pass.params.x : max(mat.coverage_params.x, 0.28);
    float edge_envelope = sin(u_across * kPi);
    float tip_fade = 1.0 - smoothstep(0.66, 1.0, v_along) * mix(0.82, 0.35, stylize);
    float coverage = clamp(edge_envelope * tip_fade * 1.38, 0.0, 1.0);
    if (coverage < cutoff) {
        r3d_discard();
    }
}
