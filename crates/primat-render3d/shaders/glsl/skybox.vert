#version 460

layout(location = 0) out vec2 v_ndc_xy;

void main() {
    uint vid = uint(gl_VertexIndex);
    vec2 pos = vec2(float((vid & 1u) << 2u) - 1.0, float((vid & 2u) << 1u) - 1.0);
    gl_Position = vec4(pos, 0.0, 1.0);
    v_ndc_xy = pos;
}
