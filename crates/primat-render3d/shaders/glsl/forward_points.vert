#version 460
#extension GL_EXT_samplerless_texture_functions : enable

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(location = 0) out vec2 v_local_xy;
layout(location = 1) out vec3 v_color_rgb;

void main() {
    uint vid = uint(gl_VertexIndex);
    uint mat_class = u_part.material_index_flags.y;
    uint stride = (mat_class == kMatClassFiber) ? 2u : 1u;
    uint pt_idx = (vid / 6u) * stride;
    uint corner = vid % 6u;

    GpuBaseVertex v = u_base_verts[pt_idx];
    vec3 world_pos = (u_part.world_mat * vec4(v.pos_pad.xyz, 1.0)).xyz;
    vec3 world_n = safe_norm3((u_part.normal_mat * vec4(v.normal_pad.xyz, 0.0)).xyz, vec3(0.0, 1.0, 0.0));

    if (u_part.material_index_flags.z != 0u && kSpecHasVertexDisplacement) {
        GpuAuxVertex a = u_aux_verts[pt_idx];
        float disp_m = 0.0;
        R3D_EVAL_TISSUE_VERTEX_DISPLACEMENT(
            u_vs_tissue_mats[u_part.material_index_flags.x], a.attr0, v.color0, v.uv1, disp_m
        );
        if (disp_m > 1e-6) {
            world_pos += world_n * disp_m;
        }
    }

    vec4 clip = u_frame.view_proj * vec4(world_pos, 1.0);
    vec2 q;
    if (corner == 0u)      { q = vec2(-1.0, -1.0); }
    else if (corner == 1u) { q = vec2( 1.0, -1.0); }
    else if (corner == 2u) { q = vec2( 1.0,  1.0); }
    else if (corner == 3u) { q = vec2(-1.0, -1.0); }
    else if (corner == 4u) { q = vec2( 1.0,  1.0); }
    else                   { q = vec2(-1.0,  1.0); }

    float radius_px = (mat_class == kMatClassFiber) ? 1.15 : 1.65;
    vec2 ndc_off = q * (radius_px * 2.0) * u_frame.viewport_size_inv.zw;
    clip.xy += ndc_off * clip.w;
    clip.z = min(clip.z + 0.00035 * clip.w, clip.w);

    vec3 V = camera_view_dir_world(u_frame, world_pos);
    float facing = clamp(abs(dot(world_n, V)) * 0.55 + 0.45, 0.35, 1.0);
    vec3 col = vec3(0.48, 0.86, 1.00);
    if (mat_class == kMatClassMineralizedWet) {
        col = vec3(1.00, 0.84, 0.46);
    } else if (mat_class == kMatClassRefractiveChamber) {
        col = vec3(0.54, 0.96, 0.72);
    } else if (mat_class == kMatClassFiber) {
        col = vec3(0.88, 0.72, 0.52);
    }

    gl_Position = clip;
    v_local_xy = q;
    v_color_rgb = col * facing;
}
