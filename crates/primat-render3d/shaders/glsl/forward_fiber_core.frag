#version 460
#extension GL_EXT_samplerless_texture_functions : enable
#define R3D_STAGE_FRAG 1

#include "compositional_shared.h"
#include "glsl/scene_bindings.glsl"
#include "glsl/forward_fiber_common.glsl"

void main() {
    vec3 T_q = safe_norm3(v_aux0.xyz, vec3(0.0, -1.0, 0.0));
    vec3 dTdx = r3d_dfdx(T_q);
    vec3 dTdy = r3d_dfdy(T_q);
    vec2 t_var = vec2(0.30 * dot(dTdx, dTdx), 0.30 * dot(dTdy, dTdy));

    FiberEvalOutput ev = evaluate_fiber_fragment_vk(t_var, false);

    if (ev.force_opaque_quad) {
        if (ev.coverage <= 0.001) {
            r3d_discard();
        }
        out_color = vec4(ev.color, 1.0);
        return;
    }

    if (ev.coverage < 0.96) {
        r3d_discard();
    }
    out_color = vec4(ev.color, 1.0);
}
