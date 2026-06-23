#version 330 core
layout (location = 0) in vec4 particleData;
layout (location = 1) in vec4 particleVelocity;

uniform mat4 view;
uniform mat4 projection;

out float v_mass;
out float v_speed;

void main() {
    vec4 actualPosition = vec4(particleData.xyz, 1.0);

    v_mass = particleData.w;
    v_speed = length(particleVelocity.xyz);
    gl_Position = projection * view * actualPosition;

    // base size scaled by mass (cubeRoot scaling), boosted so low-mass stars are visible
    float baseSize = (v_mass > 0.0 ? pow(v_mass, 0.3333) * 23.0 : 0.0);

    // Divide by depth(w) for perspective scaling
    gl_PointSize = baseSize * (100.0 / gl_Position.w);
}