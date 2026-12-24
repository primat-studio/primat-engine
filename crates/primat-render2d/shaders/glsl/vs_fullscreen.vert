#version 460
#include "render2d_shared.h"

layout(location = 0) out vec2 v_uv;

void main() {
    vec2 pos;
    vec2 uv;
    eval_fullscreen_vertex(uint(gl_VertexIndex), pos, uv);
    gl_Position = vec4(pos, 0.0, 1.0);
    v_uv = uv;
}
