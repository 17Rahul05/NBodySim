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
#include "Constants.h"

// Setup Functions
void initCuda(const unsigned int VBO_pos, const unsigned int VBO_vel);
void buildBarnesHut(float4* __restrict__ d_positions, float4* __restrict__ d_velocities, const int numParticles);
void runPhysicsStep(float dt, int activeParticles);
void runGC(int& activeParticles);
void cleanupCuda();



//! O(N^2) acceleration computation
/*
__global__ void computeAcceleration(float4* positions, float4* d_accelerations, int numParticles) {

    __shared__ float4 sharedPos[BLOCK_SIZE];

    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    float4 myPos = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < numParticles) myPos = positions[tid];
    
    float3 acceleration = make_float3(0.0f, 0.0f, 0.0f);

    int numTiles = (numParticles + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Check interaction with every other particle in the universe
    for (int tile = 0; tile < numTiles; ++tile) {
        int tileIndex = tile * BLOCK_SIZE + threadIdx.x;
        if (tileIndex < numParticles) {
            sharedPos[threadIdx.x] = positions[tileIndex];
        } else {
            sharedPos[threadIdx.x] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); // Padding -> 0 mass = 0 gravity
        }

        // Wait for threads to finish loading the cache
        __syncthreads();

        if (tid < numParticles) {
            #pragma unroll 32 // highly optimize this loop
            for (int j = 0; j < BLOCK_SIZE; ++j) {
                float4 otherPos = sharedPos[j];
                float3 dir      = make_float3(otherPos.x - myPos.x, otherPos.y - myPos.y, otherPos.z - myPos.z);
                float  distSq   = dir.x * dir.x + dir.y * dir.y + dir.z * dir.z + SOFTENING;
                float  invDist  = rsqrtf(distSq);
                float  invDist3 = invDist * invDist * invDist;
                float  accelMag = GRAVITY_CONSTANT * otherPos.w * invDist3;
    
                acceleration.x += accelMag * dir.x;
                acceleration.y += accelMag * dir.y;
                acceleration.z += accelMag * dir.z;
            }
        }

        // Wait for threads to finish math before wiping cache for next tile
        __syncthreads();
    }

    if (tid < numParticles) d_accelerations[tid] = make_float4(acceleration.x, acceleration.y, acceleration.z, 0.0f);
}
*/

//! O(N^2) Continuous Collision Detection (Swept Sphere)
/*
__global__ void detectCollisions(float4* positions, float4* prevPositions, float4* velocities, float4* collisionAccum, int* isEaten, float dt, int numParticles) {

    __shared__ float4 sharedPos[BLOCK_SIZE];
    __shared__ float4 sharedPrevPos[BLOCK_SIZE];
    __shared__ float4 sharedVel[BLOCK_SIZE];
    __shared__ float  sharedRadii[BLOCK_SIZE];

    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    float4 myPos     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 myPrevPos = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 myVel     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);    
    if (tid < numParticles) {
        myPos     = positions[tid];
        myPrevPos = prevPositions[tid];
        myVel     = velocities[tid];
    }

    const float scaleFactor = 0.05f;

    float myRadius      = cbrtf(myPos.w) * scaleFactor;
    int   bestEater     = -1;
    float bestEaterMass = -1.0f;

    int numTiles = (numParticles + BLOCK_SIZE - 1) / BLOCK_SIZE;

    for (int tile = 0; tile < numTiles; ++tile) {
        int tileIndex = tile * BLOCK_SIZE + threadIdx.x;
        if (tileIndex < numParticles) {
            float4 pos = positions[tileIndex];
            sharedPos[threadIdx.x]     = pos;
            sharedPrevPos[threadIdx.x] = prevPositions[tileIndex];
            sharedVel[threadIdx.x]     = velocities[tileIndex];
            sharedRadii[threadIdx.x]   = cbrtf(pos.w) * scaleFactor;
        } else {
            sharedPos[threadIdx.x]     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sharedPrevPos[threadIdx.x] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sharedVel[threadIdx.x]     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sharedRadii[threadIdx.x]   = 0.0f;
        }
        __syncthreads();

        if (tid < numParticles) {
            #pragma unroll 32
            for (int j = 0; j < BLOCK_SIZE; ++j) {
                if (tid == tile * BLOCK_SIZE + j) continue;
                float4 otherPos = sharedPos[j];
                bool otherIsBigger = (otherPos.w > myPos.w) || (otherPos.w == myPos.w && tile * BLOCK_SIZE + j < tid);
                if (!otherIsBigger) continue;

                float4 otherPrevPos = sharedPrevPos[j];
                float4 otherVel     = sharedVel[j];
                float  otherRadius  = sharedRadii[j];
                float  sumRadii     = myRadius + otherRadius;

                // Relative Motion in this step, in this particles POV
                float relPosx  = otherPrevPos.x - myPrevPos.x;
                float relPosy  = otherPrevPos.y - myPrevPos.y;
                float relPosz  = otherPrevPos.z - myPrevPos.z;
                float relVelx  = otherVel.x - myVel.x;
                float relVely  = otherVel.y - myVel.y;
                float relVelz  = otherVel.z - myVel.z;
                float C        = relPosx*relPosx + relPosy*relPosy + relPosz*relPosz - sumRadii*sumRadii;
                bool  collided = false;

                if (C <= 0.0f) {
                    collided = true;
                } else {
                    float A = relVelx*relVelx + relVely*relVely + relVelz*relVelz;
                    if (A > 1e-8f) {
                        float B    = 2.0f * (relPosx*relVelx + relPosy*relVely + relPosz*relVelz);
                        float disc = B*B - 4.0f*A*C;
                        if (disc >= 0.0f) {
                            float t0 = (-B - sqrtf(disc)) / (2.0f * A);
                            if (t0 >= 0.0f && t0 <= dt) collided = true;
                        }
                    }
                }

                if (collided && otherPos.w > bestEaterMass) {
                    bestEaterMass = otherPos.w;
                    bestEater = tile * BLOCK_SIZE + j;
                }
            }
        }
        __syncthreads();
    }

    if (tid < numParticles && bestEater != -1) {
        isEaten[tid] = 1;
        atomicAdd(&collisionAccum[bestEater].x, myPos.w * myVel.x);
        atomicAdd(&collisionAccum[bestEater].y, myPos.w * myVel.y);
        atomicAdd(&collisionAccum[bestEater].z, myPos.w * myVel.z);
        atomicAdd(&collisionAccum[bestEater].w, myPos.w);
    }
}
*/