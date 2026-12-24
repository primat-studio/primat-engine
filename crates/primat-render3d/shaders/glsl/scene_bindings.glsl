// Shared Set 0 & Set 1 descriptor declarations for Vulkan 3D raster shaders.
// Included after `#include "compositional_shared.h"`.

#ifndef PRIMAT_RENDER3D_GLSL_SCENE_BINDINGS_H
#define PRIMAT_RENDER3D_GLSL_SCENE_BINDINGS_H

// Set 0: Per-view / per-pass shared resources
layout(std140, set = 0, binding = 0) uniform FrameUniformBlock {
    FrameUniforms u_frame;
};
layout(std430, set = 0, binding = 1) readonly buffer LightsBlock {
    GpuLight u_lights[];
};
layout(std430, set = 0, binding = 2) readonly buffer ShadowsBlock {
    GpuShadowCascade u_cascades[];
};
layout(std430, set = 0, binding = 3) readonly buffer LightIndicesBlock {
    uint u_light_indices[];
};
layout(std430, set = 0, binding = 4) readonly buffer VsTissueMatsBlock {
    GpuComposableTissueMaterial u_vs_tissue_mats[];
};
layout(set = 0, binding = 5) uniform textureCube    u_ibl_cube;
layout(set = 0, binding = 6) uniform texture2D      u_dfg_lut;
layout(set = 0, binding = 7) uniform texture2D      u_sss_lut;
layout(set = 0, binding = 8) uniform texture2DArray u_shadow_maps;
layout(set = 0, binding = 9) uniform texture2D      u_screen_ao_tex;
layout(set = 0, binding = 10) uniform sampler       u_linear_clamp;
layout(set = 0, binding = 11) uniform sampler       u_linear_repeat;
layout(set = 0, binding = 12) uniform samplerShadow u_shadow_cmp;

// Set 1: Per-draw resources (binding 4 is declared per-material-class in fragment shaders)
layout(std140, set = 1, binding = 0) uniform PartUniformBlock {
    PartUniforms u_part;
};
layout(std430, set = 1, binding = 1) readonly buffer BaseVertsBlock {
    GpuBaseVertex u_base_verts[];
};
layout(std430, set = 1, binding = 2) readonly buffer AuxVertsBlock {
    GpuAuxVertex u_aux_verts[];
};
layout(std430, set = 1, binding = 3) readonly buffer PrevBaseVertsBlock {
    GpuBaseVertex u_prev_base_verts[];
};
layout(set = 1, binding = 5) uniform texture2D u_albedo_tex;
layout(set = 1, binding = 6) uniform texture2D u_normal_tex;
layout(set = 1, binding = 7) uniform texture2D u_orm_tex;
layout(set = 1, binding = 8) uniform texture2D u_emissive_tex;

uint get_active_light_count_vk() {
    return (u_part.light_slice_and_ids.y > 0u)
        ? u_part.light_slice_and_ids.y
        : u_frame.light_count_shadow_count_debug_mode_flags.x;
}

uint get_active_light_index_vk(uint slot) {
    return (u_part.light_slice_and_ids.y > 0u)
        ? u_light_indices[u_part.light_slice_and_ids.x + slot]
        : slot;
}

float eval_shadow_vis_vk(int shadow_idx, vec3 world_pos, vec3 geo_normal, vec3 L, float penumbra_scale, vec2 frag_xy) {
    uint cascade_count = u_frame.light_count_shadow_count_debug_mode_flags.y;
    if (shadow_idx < 0 || uint(shadow_idx) >= cascade_count) {
        return 1.0;
    }
    return evaluate_shadow_cascade_visibility(
        u_cascades[uint(shadow_idx)], u_shadow_maps, u_linear_clamp, u_shadow_cmp,
        uint(shadow_idx), world_pos, geo_normal, L, penumbra_scale, frag_xy, u_frame.env_params.w
    );
}

float eval_fiber_shadow_vis_vk(int shadow_idx, vec3 world_pos, vec3 macro_normal, vec3 L, vec2 frag_xy) {
    uint cascade_count = u_frame.light_count_shadow_count_debug_mode_flags.y;
    if (shadow_idx < 0 || uint(shadow_idx) >= cascade_count) {
        return 1.0;
    }
    return evaluate_fiber_cascade_shadow_visibility(
        u_cascades[uint(shadow_idx)], u_shadow_maps, u_shadow_cmp,
        uint(shadow_idx), world_pos, macro_normal, L, frag_xy, u_frame.env_params.w
    );
}

#endif // PRIMAT_RENDER3D_GLSL_SCENE_BINDINGS_H
