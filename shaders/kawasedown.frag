#version 330 core

out vec4 FragColor;
in  vec2 TexCoords;

uniform sampler2D image;
uniform vec2      resolution;

void main() {
    // 13-Tap Filter with star offset
    vec2 srcTexelSize = 1.0 / resolution;
    float x = srcTexelSize.x;
    float y = srcTexelSize.y;

    // A 13-Tap filter samples in a specific star pattern:
    // a - b - c
    // - j - k -
    // d - e - f
    // - l - m -
    // g - h - i
    // ('e' is the exact center of the current pixel)

    vec3 a = texture(image, vec2(TexCoords.x - 2*x, TexCoords.y + 2*y)).rgb;
    vec3 b = texture(image, vec2(TexCoords.x      , TexCoords.y + 2*y)).rgb;
    vec3 c = texture(image, vec2(TexCoords.x + 2*x, TexCoords.y + 2*y)).rgb;

    vec3 d = texture(image, vec2(TexCoords.x - 2*x, TexCoords.y)).rgb;
    vec3 e = texture(image, vec2(TexCoords.x      , TexCoords.y)).rgb;
    vec3 f = texture(image, vec2(TexCoords.x + 2*x, TexCoords.y)).rgb;

    vec3 g = texture(image, vec2(TexCoords.x - 2*x, TexCoords.y - 2*y)).rgb;
    vec3 h = texture(image, vec2(TexCoords.x      , TexCoords.y - 2*y)).rgb;
    vec3 i = texture(image, vec2(TexCoords.x + 2*x, TexCoords.y - 2*y)).rgb;

    vec3 j = texture(image, vec2(TexCoords.x - x, TexCoords.y + y)).rgb;
    vec3 k = texture(image, vec2(TexCoords.x + x, TexCoords.y + y)).rgb;
    vec3 l = texture(image, vec2(TexCoords.x - x, TexCoords.y - y)).rgb;
    vec3 m = texture(image, vec2(TexCoords.x + x, TexCoords.y - y)).rgb;

    // Jorge Jimenez weighting
    vec3 downsample = e * 0.125;
    downsample += (a + c + g + i) * 0.03125;
    downsample += (b + d + f + h) * 0.0625;
    downsample += (j + k + l + m) * 0.125;

    FragColor = vec4(downsample, 1.0);
}