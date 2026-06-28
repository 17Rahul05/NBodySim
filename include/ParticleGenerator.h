#pragma once

#include <glm/glm.hpp>
#include <vector>

class ParticleGenerator {
public:
    static void SetupParticles(unsigned int& VAO, unsigned int& VBO_pos, unsigned int& VBO_vel, int activeParticles);
    
private:
    static void BoxMuller(float& z0, float& z1);
    static void BuildDisk(float* pos, float* vel, int startIndex, int count, glm::vec3 center, glm::vec3 velOffset, float centralMass, int type);
    static void BuildEllipticalCluster(float* pos, float* vel, int startIndex, int count, glm::vec3 center, glm::vec3 velOffset, float totalMass);
};
