#version 330 core

out vec4 FragColor;

in vec2 TexCoords;

uniform sampler2D currentFrame;
uniform sampler2D historyFrame;
uniform float     blendFactor;

void main() {
    vec3 current = texture(currentFrame, TexCoords).rgb;
    vec3 history = texture(historyFrame, TexCoords).rgb;

    vec3 decayedHistory = history * (1.0 - blendFactor) - vec3(0.15); 
    decayedHistory = max(decayedHistory, vec3(0.0)); // Prevent negative colors

    vec3 accumulated = max(decayedHistory, current);
    FragColor = vec4(accumulated, 1.0f);
}