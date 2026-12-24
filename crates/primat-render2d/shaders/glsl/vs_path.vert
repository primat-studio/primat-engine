#version 460
#include "render2d_shared.h"

layout(std140, set = 0, binding = 0) uniform Render2dUniformsBlock {
    Render2dUniforms u;
};

layout(std430, set = 0, binding = 1) readonly buffer PathVertexBuffer {
    PathVertex verts[];
};

layout(location = 0) out vec2 v_px_pos;
layout(location = 1) out vec2 v_uv;
layout(location = 2) out vec4 v_color_linear;

void main() {
    PathVertex v = verts[uint(gl_VertexIndex)];
    vec2 ndc = eval_px_to_ndc(v.pos_px, u.viewport_size_px);

    gl_Position = vec4(ndc, 0.0, 1.0);
    v_px_pos = v.pos_px;
    v_uv = v.uv;
    v_color_linear = v.color_linear;
}
