#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(std430, set = 1, binding = 4) readonly buffer MaterialsBlock {
    GpuUnlitMaterial u_materials[];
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
    GpuUnlitMaterial mat = u_materials[u_part.material_index_flags.x];
    vec4 col = mat.color;
    if (mat.params.y > 0.5) {
        col *= v_color0;
    }
    if (kSpecHasAlbedoTex && mat.params.z > 0.5) {
        col *= R3D_SAMPLE_2D(u_albedo_tex, u_linear_repeat, v_uv0);
    }

    uint frame_flags = u_frame.light_count_shadow_count_debug_mode_flags.w;
    uint part_flags = u_part.light_slice_and_ids.w;
    float a2c_cov = 1.0;
    if (kSpecAlphaMasked) {
        float cutoff = mat.params.w;
        bool use_a2c = ((part_flags & kPartFlagAlphaToCoverage) != 0u) && ((frame_flags & kFrameFlagMSAAActive) != 0u);
        if (cutoff > 0.001) {
            if (use_a2c) {
                a2c_cov = clamp((col.a - cutoff) / max(r3d_fwidth(col.a), 1e-4) + 0.5, 0.0, 1.0);
                if (a2c_cov <= 1e-3) {
                    r3d_discard();
                }
            } else if (col.a < cutoff) {
                r3d_discard();
            }
        }
    }

    float scale = mix(1.0, u_frame.env_params.z, clamp(mat.params.x, 0.0, 1.0));
    vec3 rgb = col.rgb * scale;
    uint debug_mode = u_frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth) {
        rgb = eval_linear_depth_vis(u_frame, v_world_pos);
    } else if (debug_mode != kDebugViewFinal) {
        vec3 n = safe_norm3(v_world_normal, vec3(0.0, 1.0, 0.0));
        rgb = apply_debug_view_mode(
            debug_mode, rgb, col.rgb, n, 1.0, 0.0,
            1.0, rgb, vec3(0.0), 1.0, vec3(0.0)
        );
    }
    if ((part_flags & kPartFlagTransparent) != 0u) {
        float a = clamp(col.a, 0.0, 1.0);
        out_color = vec4(rgb * a, a);
        return;
    }
    out_color = vec4(rgb, a2c_cov);
}
