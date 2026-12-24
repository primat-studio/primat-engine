#version 460
#extension GL_EXT_samplerless_texture_functions : enable

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(location = 0) out vec4 v_curr_clip_unjit;
layout(location = 1) out vec4 v_prev_clip_unjit;
layout(location = 2) out vec3 v_world_normal;
layout(location = 3) out vec2 v_uv0;
layout(location = 4) out vec2 v_uv1;
layout(location = 5) out vec2 v_aux_params;

void main() {
    uint vid = uint(gl_VertexIndex);
    GpuBaseVertex v = u_base_verts[vid];
    GpuBaseVertex pv = u_prev_base_verts[vid];
    vec3 world_pos = (u_part.world_mat * vec4(v.pos_pad.xyz, 1.0)).xyz;
    vec3 prev_world_pos = (u_part.prev_world_mat * vec4(pv.pos_pad.xyz, 1.0)).xyz;
    vec3 world_n = safe_norm3((u_part.normal_mat * vec4(v.normal_pad.xyz, 0.0)).xyz, vec3(0.0, 1.0, 0.0));

    uint mat_class = u_part.material_index_flags.y;
    float roughness_hint = 0.45;
    if (mat_class == kMatClassRefractiveChamber) {
        roughness_hint = 0.10;
    } else if (mat_class == kMatClassMineralizedWet) {
        roughness_hint = 0.14;
    } else if (mat_class == kMatClassWetSurface) {
        roughness_hint = 0.16;
    } else if (mat_class == kMatClassStandard) {
        roughness_hint = 0.35;
    } else if (mat_class == kMatClassUnlit) {
        roughness_hint = 1.0;
    } else if (mat_class == kMatClassComposableTissue) {
        uint tidx = u_part.material_index_flags.x;
        float sebum = u_vs_tissue_mats[tidx].macules_and_coat.z;
        roughness_hint = mix(0.54, 0.36, clamp(sebum * v.color0.a, 0.0, 1.0));
        if (kSpecHasVertexDisplacement && u_part.material_index_flags.z != 0u) {
            GpuAuxVertex aux = u_aux_verts[vid];
            float disp_m = 0.0;
            R3D_EVAL_TISSUE_VERTEX_DISPLACEMENT(u_vs_tissue_mats[tidx], aux.attr0, v.color0, v.uv1, disp_m);
            if (disp_m > 1e-6) {
                world_pos += world_n * disp_m;
                vec3 prev_n = safe_norm3((u_part.prev_world_mat * vec4(pv.normal_pad.xyz, 0.0)).xyz, world_n);
                prev_world_pos += prev_n * disp_m;
            }
        }
    }

    gl_Position = u_frame.view_proj * vec4(world_pos, 1.0);
    v_curr_clip_unjit = u_frame.unjittered_view_proj * vec4(world_pos, 1.0);
    v_prev_clip_unjit = u_frame.prev_view_proj * vec4(prev_world_pos, 1.0);
    v_world_normal = world_n;
    v_uv0 = v.uv0;
    v_uv1 = v.uv1;
    v_aux_params = vec2(roughness_hint, 0.0);
}
