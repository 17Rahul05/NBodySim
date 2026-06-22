#version 330 core
in float v_mass;
out vec4 FragColor;

void main() {
    if (v_mass <= 0.0f) discard;

    vec2 circCoord = 2.0 * gl_PointCoord - 1.0;
    if (dot(circCoord, circCoord) > 1.0) {
        discard;
    }

    float alpha = 1.0 - length(circCoord);
    FragColor = vec4(0.0, 1.0, 1.0, alpha);
}
