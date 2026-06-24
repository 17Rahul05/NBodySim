#version 330 core

out vec4 Fragcolor;
in  vec2 TexCoords;

uniform sampler2D hdrBuffer;

void main() {
    vec3 color = texture(hdrBuffer, TexCoords).rgb;

    float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
    float weight = (luma > 0.01) ? 1.0 : 0.0;

    // R = Luminance, G = 0, B = 0, A = Weight
    Fragcolor = vec4(luma * weight, 0.0, 0.0, weight);
}