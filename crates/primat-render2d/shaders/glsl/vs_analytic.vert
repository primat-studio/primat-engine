#version 460
#include "render2d_shared.h"

layout(std140, set = 0, binding = 0) uniform Render2dUniformsBlock {
    Render2dUniforms u;
};

layout(std430, set = 0, binding = 1) readonly buffer AnalyticInstanceBuffer {
    AnalyticInstance instances[];
};

layout(location = 0) out vec2 v_px_pos;
layout(location = 1) out vec2 v_uv;
layout(location = 2) flat out uint v_instance_id;

void main() {
    uint vid = uint(gl_VertexIndex);
    uint iid = uint(gl_InstanceIndex);
    vec2 ndc;
    vec2 px_pos;
    vec2 uv;
    eval_analytic_vertex(vid, instances[iid], u.viewport_size_px, ndc, px_pos, uv);

    gl_Position = vec4(ndc, 0.0, 1.0);
    v_px_pos = px_pos;
    v_uv = uv;
    v_instance_id = iid;
}
