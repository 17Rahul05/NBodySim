#version 330 core

out vec4 FragColor;
in  vec2 TexCoords;

uniform sampler2D image;
uniform vec2      resolution;
uniform float     radius;       // adjust to spread bloom filter

void main() {
    // 9-Tap Tent filter
    vec2 tex_offset = (1.0 / resolution) * radius;

    vec3 result = texture(image, TexCoords + vec2(-tex_offset.x, -tex_offset.y)).rgb;
    result += texture(image, TexCoords + vec2( tex_offset.x, -tex_offset.y)).rgb;
    result += texture(image, TexCoords + vec2(-tex_offset.x,  tex_offset.y)).rgb;
    result += texture(image, TexCoords + vec2( tex_offset.x,  tex_offset.y)).rgb;

    result += 2.0 * texture(image, TexCoords + vec2( tex_offset.x,  0.0)).rgb;
    result += 2.0 * texture(image, TexCoords + vec2(-tex_offset.x,  0.0)).rgb;
    result += 2.0 * texture(image, TexCoords + vec2( 0.0,  tex_offset.y)).rgb;
    result += 2.0 * texture(image, TexCoords + vec2( 0.0, -tex_offset.y)).rgb;

    result += 4.0 * texture(image, TexCoords).rgb;
    FragColor = vec4(result / 16.0, 1.0);
}