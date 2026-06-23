#include "kernel.cuh"
#include <iostream>

// GC headers
#include <thrust/device_ptr.h>
#include <thrust/partition.h>
#include <thrust/execution_policy.h>
#include <thrust/tuple.h>

#define BLOCK_SIZE 256

// Global Variables for CUDA Context
cudaGraphicsResource_t vbo_pos_resource; // Bridge to OpenGL Position VBO
cudaGraphicsResource_t vbo_vel_resource; // Bridge to OpenGL Velocity VBO

// Collision Variables
float4* d_prevPositions  = nullptr; // Position at the beginning of a frame
float4* d_collisionAccum = nullptr; // (x,y,z -> momentum in x,y,z :: w -> mass)
int*    d_isEaten        = nullptr;

// Velocity Verlet Variablies
float4* d_accelerations  = nullptr;
bool    g_accelinitial   = false;

// CORE Physics Kernel
__global__ void computeAcceleration(float4* positions, float4* d_accelerations, int numParticles) {

    __shared__ float4 sharedPos[BLOCK_SIZE];

    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    float4 myPos = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < numParticles) myPos = positions[tid];
    
    float3 acceleration = make_float3(0.0f, 0.0f, 0.0f);
    float softening = 3.0f;    // softening factor prevents forces from exploding to infinity if particles collide
    float G =         0.5f;     // Gravity constant for simulation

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
                float  distSq   = dir.x * dir.x + dir.y * dir.y + dir.z * dir.z + softening;
                float  invDist  = rsqrtf(distSq);
                float  invDist3 = invDist * invDist * invDist;
                float  accelMag = G * otherPos.w * invDist3;
    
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

// Velocity Verlet Integrator (Phase 1) 
__global__ void halfStepVelocity(float4* positions, float4* velocities, float4* d_accelerations, float dt, int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    float4 myPos = positions[tid];
    float4 myVel = velocities[tid];
    float4 myAcc = d_accelerations[tid];

    myVel.x += myAcc.x * dt * 0.5f;
    myVel.y += myAcc.y * dt * 0.5f;
    myVel.z += myAcc.z * dt * 0.5f;
    myPos.x += myVel.x * dt;
    myPos.y += myVel.y * dt;
    myPos.z += myVel.z * dt;

    positions[tid] = myPos;
    velocities[tid] = myVel;
}

// Velocity Verlet Integrator (Phase 2) 
__global__ void syncVelocity(float4* velocities, float4* d_accelerations, float dt, int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    float4 myVel = velocities[tid];
    float4 myAcc = d_accelerations[tid];

    myVel.x += myAcc.x * dt * 0.5f;
    myVel.y += myAcc.y * dt * 0.5f;
    myVel.z += myAcc.z * dt * 0.5f;

    velocities[tid] = myVel;
}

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

__global__ void finalizeCollisions(float4* positions, float4* velocities, float4* collisionAccum, int* isEaten, int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    if (isEaten[tid]) {
        positions[tid].w = 0.0f;
        return;
    }

    float4 gain = collisionAccum[tid];
    if (gain.w > 0.0f) {
        float4 myPos   = positions[tid];
        float4 myVel   = velocities[tid];
        float  newMass = myPos.w + gain.w;

        myVel.x = (myPos.w * myVel.x + gain.x) / newMass;
        myVel.y = (myPos.w * myVel.y + gain.y) / newMass;
        myVel.z = (myPos.w * myVel.z + gain.z) / newMass;
        myPos.w = newMass;

        positions[tid] = myPos;
        velocities[tid] = myVel;
    }
}

// Register OpenGL VBO with CUDA
void initCuda(unsigned int VBO_pos, unsigned int VBO_vel) {
    cudaGraphicsGLRegisterBuffer(&vbo_pos_resource, VBO_pos, cudaGraphicsMapFlagsNone);
    cudaGraphicsGLRegisterBuffer(&vbo_vel_resource, VBO_vel, cudaGraphicsMapFlagsNone);

    cudaMalloc(&d_prevPositions,   NUM_PARTICLES * sizeof(float4));
    cudaMalloc(&d_collisionAccum,  NUM_PARTICLES * sizeof(float4));
    cudaMalloc(&d_accelerations,   NUM_PARTICLES * sizeof(float4));
    cudaMalloc(&d_isEaten,         NUM_PARTICLES * sizeof(int));

    std::cout << "[CUDA] Interop and Memory initialized successfully." << std::endl;
}

// Bridge Function called every time step
void runPhysicsStep(float dt, int activeParticles) {
    float4* d_positions;
    float4* d_velocities;
    size_t num_bytes;

    // Lock VBOs and get device pointer
    cudaGraphicsMapResources(1, &vbo_pos_resource, 0);
    cudaGraphicsResourceGetMappedPointer((void**)&d_positions, &num_bytes, vbo_pos_resource);
    cudaGraphicsMapResources(1, &vbo_vel_resource, 0);
    cudaGraphicsResourceGetMappedPointer((void**)&d_velocities, &num_bytes, vbo_vel_resource);

    int threadsPerBlock = BLOCK_SIZE;
    int blocksPerGrid   = (activeParticles + threadsPerBlock - 1) / threadsPerBlock;

    if (!g_accelinitial) {
        computeAcceleration <<<blocksPerGrid, threadsPerBlock>>> (d_positions, d_accelerations, activeParticles);
        g_accelinitial = true;
    }

    cudaMemcpyAsync     (d_prevPositions, d_positions, activeParticles * sizeof(float4), cudaMemcpyDeviceToDevice);
    halfStepVelocity    <<<blocksPerGrid, threadsPerBlock>>> (d_positions, d_velocities, d_accelerations, dt, activeParticles);
    computeAcceleration <<<blocksPerGrid, threadsPerBlock>>> (d_positions, d_accelerations, activeParticles);
    syncVelocity        <<<blocksPerGrid, threadsPerBlock>>> (d_velocities, d_accelerations, dt, activeParticles);

    cudaMemsetAsync     (d_collisionAccum, 0, activeParticles * sizeof(float4));
    cudaMemsetAsync     (d_isEaten, 0, activeParticles * sizeof(int));
    detectCollisions    <<<blocksPerGrid, threadsPerBlock>>> (d_positions, d_prevPositions, d_velocities, d_collisionAccum, d_isEaten, dt, activeParticles);
    finalizeCollisions  <<<blocksPerGrid, threadsPerBlock>>> (d_positions, d_velocities, d_collisionAccum, d_isEaten, activeParticles);

    // Unlock VBO so OpenGL can draw it
    cudaGraphicsUnmapResources(1, &vbo_pos_resource, 0);
    cudaGraphicsUnmapResources(1, &vbo_vel_resource, 0);
}


// GC FUNCTIONS
// ========================================
// Return new number of active particles
int compactParticles(float4* d_positions, float4* d_velocities, int currentNumParticles) {
    thrust::device_ptr<float4> dev_pos(d_positions);
    thrust::device_ptr<float4> dev_vel(d_velocities);
    thrust::device_ptr<float4> dev_prevPos(d_prevPositions);
    thrust::device_ptr<float4> dev_colAcc(d_collisionAccum);
    thrust::device_ptr<float4> dev_Accel(d_accelerations);
    thrust::device_ptr<int>    dev_dead(d_isEaten);

    auto start_it = thrust::make_zip_iterator(thrust::make_tuple(dev_pos, dev_vel, dev_prevPos, dev_colAcc, dev_Accel, dev_dead));
    auto end_it   = start_it + currentNumParticles;

    auto new_end_it = thrust::partition(thrust::device, start_it, end_it,
        [] __device__ (const thrust::tuple<float4, float4, float4, float4, float4, int>& t) {
            return thrust::get<0>(t).w > 0.0f;
        }
    );

    return new_end_it - start_it;
}

void runGC(int& activeParticles) {
    float4* d_positions;
    float4* d_velocities;
    size_t num_bytes;

    cudaGraphicsMapResources(1, &vbo_pos_resource, 0);
    cudaGraphicsResourceGetMappedPointer((void**)&d_positions, &num_bytes, vbo_pos_resource);
    cudaGraphicsMapResources(1, &vbo_vel_resource, 0);
    cudaGraphicsResourceGetMappedPointer((void**)&d_velocities, &num_bytes, vbo_vel_resource);

    activeParticles = compactParticles(d_positions, d_velocities, activeParticles);

    cudaGraphicsUnmapResources(1, &vbo_pos_resource, 0);
    cudaGraphicsUnmapResources(1, &vbo_vel_resource, 0);

    std::cout << "GC Run -> Active Particles: " << activeParticles << std::endl;
}

void cleanupCuda() {
    cudaGraphicsUnregisterResource(vbo_pos_resource);
    cudaGraphicsUnregisterResource(vbo_vel_resource);

    cudaFree(d_prevPositions);
    cudaFree(d_collisionAccum);
    cudaFree(d_accelerations);
    cudaFree(d_isEaten);
}