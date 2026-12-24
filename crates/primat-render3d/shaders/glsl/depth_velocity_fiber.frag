#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(std430, set = 1, binding = 4) readonly buffer MaterialsBlock {
    GpuFiberMaterial u_materials[];
};

layout(location = 0) in vec4 v_curr_clip_unjit;
layout(location = 1) in vec4 v_prev_clip_unjit;
layout(location = 2) in vec3 v_world_normal;
layout(location = 3) in vec2 v_uv0;
layout(location = 4) in vec2 v_uv1;
layout(location = 5) in vec2 v_aux_params;

layout(location = 0) out vec4 out_normal_roughness;
layout(location = 1) out vec2 out_velocity;

void main() {
    GpuFiberMaterial mat = u_materials[u_part.material_index_flags.x];
    float stylize = clamp(mat.hair_params.w, 0.0, 1.0);
    float cutoff = max(mat.coverage_params.x, 0.28);

    float u_across = clamp(v_uv0.x, 0.0, 1.0);
    float v_along = clamp(v_uv0.y, 0.0, 1.0);
    float raw_tag = max(v_uv1.y, 0.0);
    int profile_id = int(floor(raw_tag + 1e-4));

    if (profile_id == 13) {
        r3d_discard();
    }

    float coverage = 1.0;
    float req_core = cutoff;
    if (profile_id >= 10) {
        coverage = eval_cylindrical_fiber_coverage(
            u_across, v_along, v_uv1.x, v_aux_params.x, profile_id, stylize, v_aux_params.y
        );
        req_core = 0.96;
    } else {
        float edge_envelope = sin(u_across * kPi);
        float tip_fade = 1.0 - smoothstep(0.66, 1.0, v_along) * mix(0.82, 0.35, stylize);
        coverage = clamp(edge_envelope * tip_fade * 1.38, 0.0, 1.0);
        req_core = max(cutoff, 0.96);
    }

    if (coverage < req_core) {
        r3d_discard();
    }

    vec3 N = safe_norm3(v_world_normal, vec3(0.0, 1.0, 0.0));
    if (!gl_FrontFacing) {
        N = -N;
    }

    vec2 curr_ndc = v_curr_clip_unjit.xy / max(abs(v_curr_clip_unjit.w), 1e-6) * (v_curr_clip_unjit.w < 0.0 ? -1.0 : 1.0);
    vec2 prev_ndc = v_prev_clip_unjit.xy / max(abs(v_prev_clip_unjit.w), 1e-6) * (v_prev_clip_unjit.w < 0.0 ? -1.0 : 1.0);

    out_normal_roughness = vec4(N * 0.5 + 0.5, mix(0.32, 0.48, stylize));
    out_velocity = ndc_to_uv(curr_ndc) - ndc_to_uv(prev_ndc);
}
