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

// CORE Physics Kernel
__global__ void nBodyGravity(float4* positions, float4* velocities, float dt, int numParticles) {

    __shared__ float4 sharedPos[BLOCK_SIZE];

    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    float4 myPos = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < numParticles) myPos = positions[tid];
    
    float3 acceleration = make_float3(0.0f, 0.0f, 0.0f);
    float softening = 2.0f;     // softening factor prevents forces from exploding to infinity if particles collide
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

    if (tid < numParticles) {
        float4 myVel = velocities[tid];
        myVel.x += acceleration.x * dt;
        myVel.y += acceleration.y * dt;
        myVel.z += acceleration.z * dt;
        velocities[tid] = myVel;
    }
}

// Integration Kernel
__global__ void integrate(float4* positions, float4* velocities, float dt, int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid > numParticles) return;

    float4 myPos = positions[tid];
    float4 myVel = velocities[tid];

    myPos.x += myVel.x * dt;
    myPos.y += myVel.y * dt;
    myPos.z += myVel.z * dt;
    positions[tid] = myPos;
}

// Collision Detection Kernel
__global__ void resolveCollisions(float4* positions, float4* velocities, int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    float4 myPos = positions[tid];
    float4 myVel = velocities[tid];

    // Skip particle is mass = 0 (dead)
    if (myPos.w <= 0.0f) return;
    bool modified = false;
    bool isDead = false;

    for (int j = 0; j < numParticles; ++j) {
        if (j == tid) continue;

        float4 otherPos = positions[j];
        if (otherPos.w <= 0.0f) continue;
        float dx  = otherPos.x - myPos.x;
        float dy  = otherPos.y - myPos.y;
        float dz  = otherPos.z - myPos.z;
        float dis = sqrt(dx*dx + dy*dy + dz*dz);

        float scaleFactor  = 0.05f;
        float myRadius     = cbrtf(myPos.w)    * scaleFactor;
        float otherRadius  = cbrtf(otherPos.w) * scaleFactor;
        float collisionDis = myRadius + otherRadius;

        if (dis < collisionDis) {
            bool iAmEater = (myPos.w > otherPos.w) || (myPos.w == otherPos.w && tid < j);
            if (!iAmEater) {
                isDead = true;
                break;
            }
            
            float stolenMass = atomicExch(&positions[j].w, 0.0f);
            if (stolenMass <= 0.0f) continue;
            
            // Mass and Momentum conservation
            float4 otherVel = velocities[j];
            float  newMass  = myPos.w + stolenMass;
            
            myVel.x = (myPos.w * myVel.x + stolenMass * otherVel.x) / newMass;
            myVel.y = (myPos.w * myVel.y + stolenMass * otherVel.y) / newMass;
            myVel.z = (myPos.w * myVel.z + stolenMass * otherVel.z) / newMass;
            myPos.w = newMass;
            modified = true;
        }
    }

    if (modified && !isDead) {
        positions[tid] = myPos;
        velocities[tid] = myVel;
    }
}

// Register OpenGL VBO with CUDA
void initCuda(unsigned int VBO_pos, unsigned int VBO_vel) {
    cudaGraphicsGLRegisterBuffer(&vbo_pos_resource, VBO_pos, cudaGraphicsMapFlagsNone);
    cudaGraphicsGLRegisterBuffer(&vbo_vel_resource, VBO_vel, cudaGraphicsMapFlagsNone);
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
    int blocksPerGrid   = (NUM_PARTICLES + threadsPerBlock - 1) / threadsPerBlock;

    nBodyGravity<<<blocksPerGrid, threadsPerBlock>>>(d_positions, d_velocities, dt, activeParticles);
    integrate<<<blocksPerGrid, threadsPerBlock>>>(d_positions, d_velocities, dt, activeParticles);
    resolveCollisions<<<blocksPerGrid, threadsPerBlock>>>(d_positions, d_velocities, activeParticles);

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

    auto start_it = thrust::make_zip_iterator(thrust::make_tuple(dev_pos, dev_vel));
    auto end_it   = start_it + currentNumParticles;

    auto new_end_it = thrust::partition(thrust::device, start_it, end_it,
        [] __device__ (const thrust::tuple<float4, float4>& t) {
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
}