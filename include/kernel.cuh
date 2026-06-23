#pragma once

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include <glad/glad.h>

// CUDA Hardware headers
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

// CONSTANTS
constexpr int NUM_PARTICLES = 10000;

// Setup Functions
void initCuda(unsigned int VBO_pos, unsigned int VBO_vel);
void runPhysicsStep(float dt, int activeParticles);
void runGC(int& activeParticles);
void cleanupCuda();

// Physics kernels
// void nBodyGravity(float4* positions, float4* velocities, float dt, int numParticles);
// void integrate(float4* positions, float4* velocities, float dt, int numParticles);
// void resolveCollisions(float4* positions, float4* velocities, int numParticles);