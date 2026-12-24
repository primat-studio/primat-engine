#version 450

layout(location = 0) out vec4 v_color;

void main() {
    const vec2 positions[3] = vec2[3](
        vec2( 0.0, -0.75),
        vec2(-0.75, 0.75),
        vec2( 0.75, 0.75)
    );
    const vec4 colors[3] = vec4[3](
        vec4(1.0, 0.2, 0.1, 1.0),
        vec4(0.1, 0.9, 0.2, 1.0),
        vec4(0.1, 0.3, 1.0, 1.0)
    );
    gl_Position = vec4(positions[gl_VertexIndex], 0.0, 1.0);
    v_color = colors[gl_VertexIndex];
}
