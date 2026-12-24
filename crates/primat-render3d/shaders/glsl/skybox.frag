#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(location = 0) in vec2 v_ndc_xy;
layout(location = 0) out vec4 out_color;

void main() {
    uint debug_mode = u_frame.light_count_shadow_count_debug_mode_flags.z;
    if (debug_mode == kDebugViewLinearDepth
        || debug_mode == kDebugViewOverdraw
        || debug_mode == kDebugViewScreenVelocity
        || debug_mode == kDebugViewSsrConfidence) {
        out_color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec3 solid_rgb = u_frame.skybox_color.rgb;
    float cube_blend = clamp(u_frame.skybox_color.w, 0.0, 1.0);

    vec3 out_rgb = solid_rgb;
    if (cube_blend > 1e-4) {
        vec4 near_w = u_frame.inv_view_proj * vec4(v_ndc_xy, 1.0, 1.0);
        vec4 far_w  = u_frame.inv_view_proj * vec4(v_ndc_xy, 0.001, 1.0);
        vec3 p0 = near_w.xyz / max(abs(near_w.w), 1e-6) * (near_w.w < 0.0 ? -1.0 : 1.0);
        vec3 p1 = far_w.xyz  / max(abs(far_w.w), 1e-6)  * (far_w.w  < 0.0 ? -1.0 : 1.0);
        vec3 ray_dir = safe_norm3(p1 - p0, vec3(0.0, 0.0, -1.0));
        vec3 env_dir = rotate_y(ray_dir, -u_frame.env_params.y);
        float ibl_scale = u_frame.env_params.x * u_frame.env_params.z;
        vec3 env_rgb = R3D_SAMPLE_CUBE_LOD(u_ibl_cube, u_linear_clamp, env_dir, 0.0).rgb * ibl_scale;
        out_rgb = mix(solid_rgb, env_rgb, cube_blend);
    }

    out_color = vec4(out_rgb, 1.0);
}
