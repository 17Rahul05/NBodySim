#include "ParticleGenerator.h"
#include "PhysicsConstants.h"
#include "Physics/PhysicsEngine.cuh"
#include <glad/glad.h>
#include <glm/gtc/constants.hpp>
#include <cstdlib>
#include <cmath>
#include <algorithm>

struct diskParticle {
    int index;
    float r;
    float theta;
    float mass;
};

void ParticleGenerator::BoxMuller(float& z0, float& z1) {
    float u1 = (float)rand() / RAND_MAX;
    float u2 = (float)rand() / RAND_MAX;
    if (u1 <= 0) u1 = 1e-7f;

    float mag = std::sqrt(-2.0f * std::log(u1));
    float ang = 2.0f * glm::pi<float>() * u2;
    z0 = mag * std::cos(ang);
    z1 = mag * std::sin(ang);
}

void ParticleGenerator::BuildDisk(float* pos, float* vel, int startIndex, int count, glm::vec3 center, glm::vec3 velOffset, const GalaxyConfig& config, int type) {
    if (count <= 0) return;
    
    // Central supermassive body
    pos[startIndex * 4 + 0] = center.x; 
    pos[startIndex * 4 + 1] = center.y; 
    pos[startIndex * 4 + 2] = center.z; 
    pos[startIndex * 4 + 3] = config.blackHoleMass;
    vel[startIndex * 4 + 0] = velOffset.x; 
    vel[startIndex * 4 + 1] = velOffset.y; 
    vel[startIndex * 4 + 2] = velOffset.z; 
    vel[startIndex * 4 + 3] = 0.0f;

    std::vector<diskParticle> disk;
    disk.reserve(count - 1);
    for (int i = 1; i < count; i++) {
        int idx = startIndex + i;
        float u      = (float)rand()  / RAND_MAX;
        
        float rMinSq = config.diskInnerRadius * config.diskInnerRadius;
        float rMaxSq = config.diskOuterRadius * config.diskOuterRadius;
        
        if (type == 3) { // Ring Galaxy
            rMinSq = (config.diskOuterRadius * 0.75f) * (config.diskOuterRadius * 0.75f);
        }
        
        float r      = std::sqrt(rMinSq + u * (rMaxSq - rMinSq));
        float g0, g1;
        BoxMuller(g0, g1);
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
        float y = g0 * config.diskScaleHeight;
        float base_mass = ((float)rand() / RAND_MAX) * 0.4f + 0.05f;
        float mass = base_mass * (40000.0f / count); // scale mass to maintain stability

        pos[idx * 4 + 0] = center.x + x;
        pos[idx * 4 + 1] = center.y + y;
        pos[idx * 4 + 2] = center.z + z;
        pos[idx * 4 + 3] = mass;
        vel[idx * 4 + 1] = velOffset.y + g1 * (config.diskScaleHeight * 0.05f);
        disk.push_back({idx, r, theta, mass});
    }

    std::sort(disk.begin(), disk.end(), [](const diskParticle& a, const diskParticle& b) { return a.r < b.r; });
    float enclosedDiskMass = 0.0f;
    for (const auto& d : disk) {
        float enclosedMass = config.blackHoleMass + enclosedDiskMass;
        enclosedDiskMass += d.mass;
        float vCirc = std::sqrtf((G * enclosedMass) / d.r);
        float rg0, rg1;
        BoxMuller(rg0, rg1);
        float vRadial     = rg0 * vCirc * config.velocityDispersionFrac;
        float vTangential = rg1 * vCirc * config.velocityDispersionFrac * 0.5f + vCirc;
        float vx = vRadial * std::cos(d.theta) - vTangential * std::sin(d.theta);
        float vz = vRadial * std::sin(d.theta) + vTangential * std::cos(d.theta);
        
        vel[d.index * 4 + 0] = velOffset.x + vx;
        vel[d.index * 4 + 2] = velOffset.z + vz;
        vel[d.index * 4 + 3] = 0.0f;
    }
}

void ParticleGenerator::BuildEllipticalCluster(float* pos, float* vel, int startIndex, int count, glm::vec3 center, glm::vec3 velOffset, const GalaxyConfig& config, float totalMass) {
    if (count <= 0) return;
    float massPerParticle = totalMass / count;
    for (int i = 0; i < count; i++) {
        int idx = startIndex + i;
        float g0, g1, g2, g3;
        BoxMuller(g0, g1);
        BoxMuller(g2, g3);
        
        // positions in a gaussian sphere
        float R = config.diskOuterRadius * 0.4f;
        pos[idx * 4 + 0] = center.x + g0 * R + (i * 1e-6f);
        pos[idx * 4 + 1] = center.y + g1 * R + (i * 1e-6f);
        pos[idx * 4 + 2] = center.z + g2 * R + (i * 1e-6f);
        pos[idx * 4 + 3] = massPerParticle;
        
        // velocity dispersion based on virial theorem loosely
        float vDisp = std::sqrt(G * totalMass / (config.diskOuterRadius * 0.5f)) * 0.5f;
        BoxMuller(g0, g1);
        BoxMuller(g2, g3);
        
        vel[idx * 4 + 0] = velOffset.x + g0 * vDisp;
        vel[idx * 4 + 1] = velOffset.y + g1 * vDisp;
        vel[idx * 4 + 2] = velOffset.z + g2 * vDisp;
        vel[idx * 4 + 3] = 0.0f;
    }
}

void ParticleGenerator::SetupParticles(unsigned int& VAO, unsigned int& VBO_pos, unsigned int& VBO_vel, int activeParticles) {
    size_t bufferSize = activeParticles * sizeof(float) * 4;
    float* initialPositions = new float[activeParticles * 4];
    float* initialVelocities = new float[activeParticles * 4];

    // Change this value to switch galaxies! Recompiling will now be lightning fast.
    // 0: Saturn, 1: Spiral, 2: Colliding, 3: Ring, 4: Elliptical
    int GALAXY_TYPE = 1;

    // Define configuration based on galaxy type
    GalaxyConfig config;
    config.diskInnerRadius = 15.0f;
    config.diskOuterRadius = 150.0f;
    config.diskScaleHeight = 4.0f;

    if (GALAXY_TYPE == 0 || GALAXY_TYPE == 3 || GALAXY_TYPE == 4) {
        config.blackHoleMass = 50000.0f;
        config.velocityDispersionFrac = 0.1f;
        config.softening = 1.5f;
    } else { // Spiral (1) and Colliding (2)
        config.blackHoleMass = 150000.0f;
        config.velocityDispersionFrac = 0.1f;
        config.softening = 3.0f;
    }

    if (GALAXY_TYPE == 0 || GALAXY_TYPE == 1 || GALAXY_TYPE == 3) {
        BuildDisk(initialPositions, initialVelocities, 0, activeParticles, glm::vec3(0.0f), glm::vec3(0.0f), config, GALAXY_TYPE);
    } else if (GALAXY_TYPE == 2) { // Colliding
        int half = activeParticles / 2;
        // Two smaller galaxies approaching each other slowly
        GalaxyConfig config2 = config;
        config2.blackHoleMass = config.blackHoleMass * 0.5f;
        BuildDisk(initialPositions, initialVelocities, 0, half, glm::vec3(-400.0f, 0.0f, 0.0f), glm::vec3(15.0f, 0.0f, 1.0f), config2, 1);
        BuildDisk(initialPositions, initialVelocities, half, activeParticles - half, glm::vec3(400.0f, 0.0f, 0.0f), glm::vec3(-15.0f, 0.0f, -1.0f), config2, 1);
    } else if (GALAXY_TYPE == 4) { // Elliptical
        BuildEllipticalCluster(initialPositions, initialVelocities, 0, activeParticles, glm::vec3(0.0f), glm::vec3(0.0f), config, config.blackHoleMass + 40000.0f);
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

    initCuda(VBO_pos, VBO_vel, activeParticles, config.softening);
    delete[] initialPositions;
    delete[] initialVelocities;
}
