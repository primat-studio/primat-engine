#version 460
#define R2D_FRAGMENT_STAGE 1
#include "render2d_shared.h"

layout(std140, set = 0, binding = 0) uniform BlurParamsBlock {
    BlurParams p;
};

layout(set = 0, binding = 1) uniform sampler2D u_src_tex;

layout(location = 0) in vec2 v_uv;

layout(location = 0) out vec4 out_color;

void main() {
    out_color = eval_gaussian_blur(v_uv, p, u_src_tex);
}
