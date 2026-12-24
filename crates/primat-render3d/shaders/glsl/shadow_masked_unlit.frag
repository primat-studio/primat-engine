#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(std430, set = 1, binding = 4) readonly buffer MaterialsBlock {
    GpuUnlitMaterial u_materials[];
};

layout(location = 0) in vec4 v_color0;
layout(location = 1) in vec2 v_uv0;

void main() {
    GpuUnlitMaterial mat = u_materials[u_part.material_index_flags.x];
    float alpha = mat.color.a;
    if (mat.params.y > 0.5) {
        alpha *= v_color0.a;
    }
    if (mat.params.z > 0.5) {
        alpha *= R3D_SAMPLE_2D(u_albedo_tex, u_linear_repeat, v_uv0).a;
    }
    float cutoff = mat.params.w;
    if (cutoff > 0.001 && alpha < cutoff) {
        r3d_discard();
    }
}
