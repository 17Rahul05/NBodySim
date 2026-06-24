#pragma once

inline float quadVertices[] = {
    // positions   // textures
    -1.0f,  1.0f,  0.0f, 1.0f,
    -1.0f, -1.0f,  0.0f, 0.0f,
     1.0f, -1.0f,  1.0f, 0.0f,

    -1.0f,  1.0f,  0.0f, 1.0f,
     1.0f, -1.0f,  1.0f, 0.0f,
     1.0f,  1.0f,  1.0f, 1.0f
};

void setupParticles (unsigned int& VAO, unsigned int& VBO_pos, unsigned int& VBO_vel, int activeParticles);
void setupQuad      (unsigned int& quadVAO, unsigned int& quadVBO);
void setupHDRBuffer (unsigned int& FBO, unsigned int& CBT, unsigned int& RBO, unsigned int* accumFBO, unsigned int* accumCBT, int width, int height);