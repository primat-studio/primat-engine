#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"

layout(std430, set = 1, binding = 4) readonly buffer MaterialsBlock {
    GpuStandardMaterial u_materials[];
};

layout(location = 0) in vec4 v_color0;
layout(location = 1) in vec2 v_uv0;

void main() {
    GpuStandardMaterial mat = u_materials[u_part.material_index_flags.x];
    uint tex_flags = r3d_as_uint(mat.clearcoat_and_flags.w);
    float alpha = mat.base_color.a;
    if ((tex_flags & kStdTexFlagUseVertexColor) != 0u) {
        alpha *= v_color0.a;
    }
    if ((tex_flags & kStdTexFlagAlbedo) != 0u) {
        alpha *= R3D_SAMPLE_2D(u_albedo_tex, u_linear_repeat, v_uv0).a;
    }
    float cutoff = mat.clearcoat_and_flags.z;
    if (cutoff > 0.001 && alpha < cutoff) {
        r3d_discard();
    }
}
