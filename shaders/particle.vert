#version 330 core
layout (location = 0) in vec4 particleData;

uniform mat4 view;
uniform mat4 projection;
out float v_mass;

void main() {
    vec4 actualPosition = vec4(particleData.xyz, 1.0);
    v_mass = particleData.w;

    gl_Position = projection * view * actualPosition;

    // base size scaled by mass (logarithmic scaling)
    float baseSize = (v_mass > 0.0 ? 3.0 + log(v_mass) * 3.0 : 1.0);

    // Divide by depth(w) for perspective scaling
    gl_PointSize = baseSize * (100.0 / gl_Position.w);
}
