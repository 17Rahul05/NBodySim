#pragma once
#include <glad/glad.h>

// CUDA Hardware headers
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

// CONSTANTS
constexpr int NUM_PARTICLES = 10000;

// Setup Functions
void initCuda(unsigned int VBO, float* initialVelocities);
void runPhysicsStep(float dt);
void cleanupCuda();