#pragma once

// Bridge Functions called by main.cpp
void initCuda(const unsigned int VBO_pos, const unsigned int VBO_vel, int maxParticles, float softening);
void runPhysicsStep(float dt, int activeParticles);
void runGC(int& activeParticles);
void cleanupCuda();
