#version 330 core
in float v_mass;
in float v_speed;
out vec4 FragColor;

void main() {
    if (v_mass <= 0.0) discard;

    vec2 circCoord = 2.0 * gl_PointCoord - 1.0;
    float d = length(circCoord);
    if (d > 1.0) discard;

    // --- Supermassive black hole gets its own look, not the speed gradient ---
    // (it has near-zero velocity, so the speed-based palette would render it
    //  as a flat blue disc, not as a black hole)
    const float BH_MASS_THRESHOLD = 30000.0;
    if (v_mass > BH_MASS_THRESHOLD) {
        discard;
        // vec3 eventHorizon  = vec3(0.0, 0.0, 0.0);
        // vec3 accretionGlow = vec3(1.0, 0.45, 0.12);

        // // thin bright rim near the silhouette edge, pure black everywhere else
        // float rim = smoothstep(0.55, 0.85, d) - smoothstep(0.85, 1.0, d);
        // vec3  color = mix(eventHorizon, accretionGlow, clamp(rim * 2.0, 0.0, 1.0));

        // FragColor = vec4(color, 1.0); // fully opaque, occludes what's behind it
        // return;
    }

    // --- Speed -> color, blackbody-style ramp (cool blue -> white -> hot orange) ---
    float minSpeed = 15.0;
    float maxSpeed = 35.0;
    float t = clamp((v_speed - minSpeed) / (maxSpeed - minSpeed), 0.0, 1.0);
    t = pow(t, 0.45);

    vec3 coldColor        = vec3(0.20, 0.35, 0.95); // cool indigo-blue
    vec3 midColor         = vec3(0.95, 0.95, 1.00); // white-hot
    vec3 hotColor         = vec3(1.00, 0.45, 0.15); // fiery orange
    vec3 massiveBodyColor = vec3(0.8,  0.1,  1.0);  // neon purple

    vec3 color;
    if (t < 0.5) {
        color = mix(coldColor, midColor, t * 2.0);
    } else {
        color = mix(midColor, hotColor, (t - 0.5) * 2.0);
    }

    // mass based coloring
    float massFactor = clamp((v_mass - 0.5) / 3.0, 0.0, 1.0);
    color = mix(color, massiveBodyColor, massFactor);

    float glow = smoothstep(1.0, 0.2, d);
    float intensity = 2.5; 
    FragColor = vec4(color * intensity, glow);
}
