#version 330 core

out vec4 FragColor;

in vec2 TexCoords;

uniform sampler2D hdrBuffer;
uniform sampler2D bloomBlur;
uniform float     exposure;     // initially 0.319897

uniform bool enablebloom;

// ACES Filmic Tone Mapping
vec3 ACESFilm(vec3 x) {
    float a = 2.51f;
    float b = 0.03f;
    float c = 2.43f;
    float d = 0.59f;
    float e = 0.14f;

    return clamp((x*(a*x+b)) / (x*(c*x+d)+e), 0.0f, 1.0f);
}

void main() {
    const float gamma = 2.2;
    vec3 hdrColor = texture(hdrBuffer, TexCoords).rgb;
    vec3 bloomClr = texture(bloomBlur, TexCoords).rgb;
    if (enablebloom) hdrColor += bloomClr;
    hdrColor *= exposure;
    
    vec3 mapped   = ACESFilm(hdrColor);
    
    mapped = pow(mapped, vec3(1.0 / gamma));

    FragColor = vec4(mapped, 1.0f);
}