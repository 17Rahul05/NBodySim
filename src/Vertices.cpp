#include "Vertices.h"
#include "Constants.h"
#include "kernel.cuh"
#include <glad/glad.h>
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <iostream>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

// Box-Muller Transform
void boxMuller(float& z0, float& z1) {
    float u1 = (float)rand() / RAND_MAX;
    float u2 = (float)rand() / RAND_MAX;
    if (u1 <= 0) u1 = 1e-7f;

    float mag = std::sqrt(-2.0f * std::log(u1));
    float ang = 2.0f * glm::pi<float>() * u2;
    z0 = mag * std::cos(ang);
    z1 = mag * std::sin(ang);
}

void setupParticles(unsigned int& VAO, unsigned int& VBO_pos, unsigned int& VBO_vel, int activeParticles) {
    size_t bufferSize = NUM_PARTICLES * sizeof(float) * 4;
    float* initialPositions = new float[NUM_PARTICLES * 4];
    float* initialVelocities = new float[NUM_PARTICLES * 4];

    initialPositions[0] = 0.0f;
    initialPositions[1] = 0.0f;
    initialPositions[2] = 0.0f;
    initialPositions[3] = BLACK_HOLE_MASS;
    initialVelocities[0] = 0.0f;
    initialVelocities[1] = 0.0f;
    initialVelocities[2] = 0.0f;
    initialVelocities[3] = 0.0f;

    struct diskParticle {
        int index;
        float r;
        float theta;
        float mass;
    };

    std::vector<diskParticle> disk;
    disk.reserve(activeParticles - 1);

    for (int i = 1; i < NUM_PARTICLES; i++) {
        // Positions in polar coords
        float theta  = ((float)rand() / RAND_MAX) * 2.0f * glm::pi<float>();
        float u      = (float)rand()  / RAND_MAX;
        float rMinSq = DISK_INNER_RADIUS * DISK_INNER_RADIUS;
        float rMaxSq = DISK_OUTER_RADIUS * DISK_OUTER_RADIUS;
        float r      = std::sqrt(rMinSq + u * (rMaxSq - rMinSq));

        float x = r * std::cos(theta);
        float z = r * std::sin(theta);

        // Height via Box-Muller: a soft Gaussian thickness transform
        float g0, g1;
        boxMuller(g0, g1);
        float y    = g0 * DISK_SCALE_HEIGHT;
        float mass = ((float)rand() / RAND_MAX) * 0.4f + 0.05f;

        initialPositions[i * 4 + 0] = x;
        initialPositions[i * 4 + 1] = y;
        initialPositions[i * 4 + 2] = z;
        initialPositions[i * 4 + 3] = mass;
        initialVelocities[i * 4 + 1] =  g1 * (DISK_SCALE_HEIGHT * 0.05f);
        disk.push_back({i, r, theta, mass});
    }

    float enclosedDiskMass       = 0.0f;

    std::vector<int> order(disk.size());
    for (size_t k = 0; k < order.size(); ++k) order[k] = (int)k;
    std::sort(order.begin(), order.end(), [&disk](int a, int b) {
        return disk[a].r < disk[b].r;
    });

    for (int k : order) {
        const diskParticle& d = disk[k];
        float enclosedMass = BLACK_HOLE_MASS + enclosedDiskMass;
        enclosedDiskMass += d.mass;

        float vCirc = std::sqrtf((GRAVITY_CONSTANT * enclosedMass) / d.r);

        float rg0, rg1;
        boxMuller(rg0, rg1);
        float vRadial     = rg0 * vCirc * VELOCITY_DISPERSION_FRAC;
        float vTangential = rg1 * vCirc * VELOCITY_DISPERSION_FRAC * 0.5f + vCirc;

        float vx = vRadial * std::cos(d.theta) - vTangential * std::sin(d.theta);
        float vz = vRadial * std::sin(d.theta) + vTangential * std::cos(d.theta);

        initialVelocities[d.index * 4 + 0] = vx;
        initialVelocities[d.index * 4 + 2] = vz;
        initialVelocities[d.index * 4 + 3] = 0.0f;
    }

    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO_pos);
    glGenBuffers(1, &VBO_vel);

    glBindVertexArray(VAO);

    glBindBuffer(GL_ARRAY_BUFFER, VBO_pos);
    glBufferData(GL_ARRAY_BUFFER, bufferSize, initialPositions, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);

    glBindBuffer(GL_ARRAY_BUFFER, VBO_vel);
    glBufferData(GL_ARRAY_BUFFER, bufferSize, initialVelocities, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(1);
    glBindVertexArray(0);

    initCuda(VBO_pos, VBO_vel);
    delete[] initialPositions;
    delete[] initialVelocities;
}

void setupQuad (unsigned int& quadVAO, unsigned int& quadVBO) {
    glGenVertexArrays(1, &quadVAO);
    glGenBuffers(1, &quadVBO);

    glBindVertexArray(quadVAO);
    glBindBuffer(GL_ARRAY_BUFFER, quadVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quadVertices), quadVertices, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glBindVertexArray(0);
}

void setupHDRBuffer (unsigned int& FBO, unsigned int& CBT, unsigned int& RBO, unsigned int* accumFBO, unsigned int* accumCBT, int width, int height) {
    glGenFramebuffers(1, &FBO);
    glBindFramebuffer(GL_FRAMEBUFFER, FBO);

    glGenTextures(1, &CBT);
    glBindTexture(GL_TEXTURE_2D, CBT);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, width, height, 0, GL_RGBA, GL_FLOAT, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, CBT, 0);

    glGenRenderbuffers(1, &RBO);
    glBindRenderbuffer(GL_RENDERBUFFER, RBO);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT, width, height);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, RBO);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        std::cout << "HDR FRAMEBUFFER FAILED" << std::endl;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glGenFramebuffers(2, accumFBO);
    glGenTextures(2, accumCBT);
    for (unsigned int i = 0; i < 2; ++i) {
        glBindFramebuffer(GL_FRAMEBUFFER, accumFBO[i]);
        glBindTexture(GL_TEXTURE_2D, accumCBT[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, width, height, 0, GL_RGBA, GL_FLOAT, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, accumCBT[i], 0);
        
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void setupBloomBuffers (unsigned int& bloomFBO, unsigned int& bloomCBT, unsigned int* mipFBO, unsigned int* mipCB, glm::vec2* mipSizes, int width, int height) {
    glGenFramebuffers(1, &bloomFBO);
    glBindFramebuffer(GL_FRAMEBUFFER, bloomFBO);
    glGenTextures(1, &bloomCBT);
    glBindTexture(GL_TEXTURE_2D, bloomCBT);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, width, height, 0, GL_RGBA, GL_FLOAT, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, bloomCBT, 0);

    // Generate Mip Chain (Dual Kawase)
    glm::vec2 currSize((float)width, (float)height);
    for (unsigned int i = 0; i < 5; ++i) {
        currSize /= 2.0f;   // half resolution
        mipSizes[i] = currSize;

        glGenFramebuffers(1, &mipFBO[i]);
        glBindFramebuffer(GL_FRAMEBUFFER, mipFBO[i]);
        glGenTextures(1, &mipCB[i]);
        glBindTexture(GL_TEXTURE_2D, mipCB[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, (int)currSize.x, (int)currSize.y, 0, GL_RGBA, GL_FLOAT, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, mipCB[i], 0);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void setupLuminBuffers(unsigned int &luminFBO, unsigned int &luminCB) {
    glGenFramebuffers(1, &luminFBO);
    glBindFramebuffer(GL_FRAMEBUFFER, luminFBO);
    glGenTextures(1, &luminCB);
    glBindTexture(GL_TEXTURE_2D, luminCB);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, 256, 256, 0, GL_RGBA, GL_FLOAT, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glGenerateMipmap(GL_TEXTURE_2D);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, luminCB, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}