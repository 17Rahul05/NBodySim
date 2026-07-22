#pragma once

#include <glm/glm.hpp>
#include <vector>

struct GalaxyConfig {
    float blackHoleMass;
    float velocityDispersionFrac;
    float diskInnerRadius;
    float diskOuterRadius;
    float diskScaleHeight;
    float softening;
};

class ParticleGenerator {
public:
    static void SetupParticles(unsigned int& VAO, unsigned int& VBO_pos, unsigned int& VBO_vel, int activeParticles);
    
private:
    static void BoxMuller(float& z0, float& z1);
    static void BuildDisk(float* pos, float* vel, int startIndex, int count, glm::vec3 center, glm::vec3 velOffset, const GalaxyConfig& config, int type);
    static void BuildEllipticalCluster(float* pos, float* vel, int startIndex, int count, glm::vec3 center, glm::vec3 velOffset, const GalaxyConfig& config, float totalMass);
};
