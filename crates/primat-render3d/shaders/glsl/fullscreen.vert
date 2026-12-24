#version 460

#include "shared_lang.h"
#include "common_shared.h"

layout(location = 0) out vec2 v_uv;

void main() {
    uint vid = uint(gl_VertexIndex);
    vec2 pos = vec2(float((vid & 1u) << 2u) - 1.0, float((vid & 2u) << 1u) - 1.0);
    gl_Position = vec4(pos, 0.0, 1.0);
    v_uv = ndc_to_uv(pos);
}
