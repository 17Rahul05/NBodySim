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

struct diskParticle {
    int index;
    float r;
    float theta;
    float mass;
};

void buildDisk(float* pos, float* vel, int startIndex, int count, glm::vec3 center, glm::vec3 velOffset, float centralMass, int type) {
    if (count <= 0) return;
    
    // Central supermassive body
    pos[startIndex * 4 + 0] = center.x; 
    pos[startIndex * 4 + 1] = center.y; 
    pos[startIndex * 4 + 2] = center.z; 
    pos[startIndex * 4 + 3] = centralMass;
    vel[startIndex * 4 + 0] = velOffset.x; 
    vel[startIndex * 4 + 1] = velOffset.y; 
    vel[startIndex * 4 + 2] = velOffset.z; 
    vel[startIndex * 4 + 3] = 0.0f;

    std::vector<diskParticle> disk;
    disk.reserve(count - 1);
    for (int i = 1; i < count; i++) {
        int idx = startIndex + i;
        float u      = (float)rand()  / RAND_MAX;
        
        float rMinSq = DISK_INNER_RADIUS * DISK_INNER_RADIUS;
        float rMaxSq = DISK_OUTER_RADIUS * DISK_OUTER_RADIUS;
        
        if (type == 3) { // Ring Galaxy
            rMinSq = (DISK_OUTER_RADIUS * 0.75f) * (DISK_OUTER_RADIUS * 0.75f);
        }
        
        float r      = std::sqrt(rMinSq + u * (rMaxSq - rMinSq));
        float g0, g1;
        boxMuller(g0, g1);
        float theta = 0.0f;

        if (type == 1) { // Spiral
            float armTwist = 3.0f;
            float spiralTheta = armTwist * (r - std::sqrt(rMinSq)) / (std::sqrt(rMaxSq) - std::sqrt(rMinSq));
            int armIndex = rand() % 2;
            float scatter = g0 * 0.4f * (r / std::sqrt(rMaxSq));
            theta = spiralTheta + (armIndex * glm::pi<float>()) + scatter;
        } else { // Saturn or Ring
            theta  = ((float)rand() / RAND_MAX) * 2.0f * glm::pi<float>();
        }

        float x = r * std::cos(theta);
        float z = r * std::sin(theta);
        float y = g0 * DISK_SCALE_HEIGHT;
        float base_mass = ((float)rand() / RAND_MAX) * 0.4f + 0.05f;
        float mass = base_mass * (40000.0f / NUM_PARTICLES); // scale mass to maintain stability

        pos[idx * 4 + 0] = center.x + x;
        pos[idx * 4 + 1] = center.y + y;
        pos[idx * 4 + 2] = center.z + z;
        pos[idx * 4 + 3] = mass;
        vel[idx * 4 + 1] = velOffset.y + g1 * (DISK_SCALE_HEIGHT * 0.05f);
        disk.push_back({idx, r, theta, mass});
    }

    std::sort(disk.begin(), disk.end(), [](const diskParticle& a, const diskParticle& b) { return a.r < b.r; });
    float enclosedDiskMass = 0.0f;
    for (const auto& d : disk) {
        float enclosedMass = centralMass + enclosedDiskMass;
        enclosedDiskMass += d.mass;
        float vCirc = std::sqrtf((G * enclosedMass) / d.r);
        float rg0, rg1;
        boxMuller(rg0, rg1);
        float vRadial     = rg0 * vCirc * VELOCITY_DISPERSION_FRAC;
        float vTangential = rg1 * vCirc * VELOCITY_DISPERSION_FRAC * 0.5f + vCirc;
        float vx = vRadial * std::cos(d.theta) - vTangential * std::sin(d.theta);
        float vz = vRadial * std::sin(d.theta) + vTangential * std::cos(d.theta);
        
        vel[d.index * 4 + 0] = velOffset.x + vx;
        vel[d.index * 4 + 2] = velOffset.z + vz;
        vel[d.index * 4 + 3] = 0.0f;
    }
}

void buildEllipticalCluster(float* pos, float* vel, int startIndex, int count, glm::vec3 center, glm::vec3 velOffset, float totalMass) {
    if (count <= 0) return;
    float massPerParticle = totalMass / count;
    for (int i = 0; i < count; i++) {
        int idx = startIndex + i;
        float g0, g1, g2, g3;
        boxMuller(g0, g1);
        boxMuller(g2, g3);
        
        // positions in a gaussian sphere
        float R = DISK_OUTER_RADIUS * 0.4f;
        pos[idx * 4 + 0] = center.x + g0 * R + (i * 1e-6f);
        pos[idx * 4 + 1] = center.y + g1 * R + (i * 1e-6f);
        pos[idx * 4 + 2] = center.z + g2 * R + (i * 1e-6f);
        pos[idx * 4 + 3] = massPerParticle;
        
        // velocity dispersion based on virial theorem loosely
        float vDisp = std::sqrt(G * totalMass / (DISK_OUTER_RADIUS * 0.5f)) * 0.5f;
        boxMuller(g0, g1);
        boxMuller(g2, g3);
        
        vel[idx * 4 + 0] = velOffset.x + g0 * vDisp;
        vel[idx * 4 + 1] = velOffset.y + g1 * vDisp;
        vel[idx * 4 + 2] = velOffset.z + g2 * vDisp;
        vel[idx * 4 + 3] = 0.0f;
    }
}

void setupParticles(unsigned int& VAO, unsigned int& VBO_pos, unsigned int& VBO_vel, int activeParticles) {
    size_t bufferSize = activeParticles * sizeof(float) * 4;
    float* initialPositions = new float[activeParticles * 4];
    float* initialVelocities = new float[activeParticles * 4];

    // Change this value to switch galaxies! Recompiling will now be lightning fast.
    // 0: Saturn, 1: Spiral, 2: Colliding, 3: Ring, 4: Elliptical
    int GALAXY_TYPE = 1;

    if (GALAXY_TYPE == 0 || GALAXY_TYPE == 1 || GALAXY_TYPE == 3) {
        buildDisk(initialPositions, initialVelocities, 0, activeParticles, glm::vec3(0.0f), glm::vec3(0.0f), BLACK_HOLE_MASS, GALAXY_TYPE);
    } else if (GALAXY_TYPE == 2) { // Colliding
        int half = NUM_PARTICLES / 2;
        // Two smaller galaxies approaching each other slowly
        buildDisk(initialPositions, initialVelocities, 0, half, glm::vec3(-400.0f, 0.0f, 0.0f), glm::vec3(15.0f, 0.0f, 1.0f), BLACK_HOLE_MASS * 0.5f, 1);
        buildDisk(initialPositions, initialVelocities, half, activeParticles - half, glm::vec3(400.0f, 0.0f, 0.0f), glm::vec3(-15.0f, 0.0f, -1.0f), BLACK_HOLE_MASS * 0.5f, 1);
    } else if (GALAXY_TYPE == 4) { // Elliptical
        buildEllipticalCluster(initialPositions, initialVelocities, 0, activeParticles, glm::vec3(0.0f), glm::vec3(0.0f), BLACK_HOLE_MASS + 40000.0f);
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