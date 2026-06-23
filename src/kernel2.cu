#include "kernel.cuh"
#include <iostream>

#define BLOCK_SIZE 256

// Global Variables for CUDA Context
cudaGraphicsResource_t vbo_pos_resource; // Bridge to OpenGL Position VBO
cudaGraphicsResource_t vbo_vel_resource; // Bridge to OpenGL Velocity VBO

// Collision pipeline scratch buffers (allocated once in initCuda).
// prevPositions: snapshot of positions taken right before integrate() moves
//   them, so collision detection has both the start-of-step and end-of-step
//   position for each particle (needed for the swept-sphere test below).
// collisionAccum: per-particle accumulator (x = mass gained, y/z/w = momentum
//   gained on x/y/z) written via atomicAdd by particles that get eaten this
//   frame, then applied to the eater in a separate pass.
// isEaten: set by a particle's own thread if it determined it got eaten.
float4* d_prevPositions  = nullptr;
float4* d_collisionAccum = nullptr;
int*    d_isEaten        = nullptr;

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

// ---------------------------------------------------------------------------
// Collision Pass 1: Detect (read-only on positions/velocities)
// ---------------------------------------------------------------------------
// Each thread only decides whether ITS OWN particle gets eaten this frame —
// it never writes to another particle's position/velocity slot, so there's
// no cross-thread write race. If it finds a bigger particle touching it
// during this step, it atomically deposits its mass/momentum into that
// eater's accumulator slot (safe: atomicAdd is well-defined across blocks).
//
// "Touching during this step" is a swept-sphere test, not just an
// end-of-step distance check: relPos(t) = relPos0 + relVel * t for
// t in [0, dt], solved for the earliest t where the separation equals the
// sum of the two radii. This catches fast movers (especially near the black
// hole, where orbital speed spikes hardest) that would otherwise tunnel
// past each other between frames and never register as colliding.
__global__ void detectCollisions(float4* positions, float4* prevPositions, float4* velocities,
                                  float4* collisionAccum, int* isEaten,
                                  float dt, int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    float4 myPos = positions[tid];
    if (myPos.w <= 0.0f) return; // already dead

    float4 myPrev = prevPositions[tid];
    float4 myVel  = velocities[tid];

    const float scaleFactor = 0.05f; // must match the renderer's mental model, not its point size
    float myRadius = cbrtf(myPos.w) * scaleFactor;

    int   bestEater     = -1;
    float bestEaterMass = -1.0f;

    for (int j = 0; j < numParticles; ++j) {
        if (j == tid) continue;

        float4 otherPos = positions[j];
        if (otherPos.w <= 0.0f) continue;

        // Only a bigger particle can eat me; same tie-break rule as before
        // (equal mass -> lower index wins), just inverted to "is the OTHER
        // particle the winner against me".
        bool otherIsBigger = (otherPos.w > myPos.w) || (otherPos.w == myPos.w && j < tid);
        if (!otherIsBigger) continue;

        float4 otherPrev = prevPositions[j];
        float4 otherVel  = velocities[j];

        float otherRadius = cbrtf(otherPos.w) * scaleFactor;
        float sumRadii     = myRadius + otherRadius;

        // Relative motion over this step, in the other particle's frame
        float relPos0x = otherPrev.x - myPrev.x;
        float relPos0y = otherPrev.y - myPrev.y;
        float relPos0z = otherPrev.z - myPrev.z;

        float relVelx = otherVel.x - myVel.x;
        float relVely = otherVel.y - myVel.y;
        float relVelz = otherVel.z - myVel.z;

        float C = relPos0x*relPos0x + relPos0y*relPos0y + relPos0z*relPos0z - sumRadii*sumRadii;

        bool collided = false;

        if (C <= 0.0f) {
            // Already overlapping at the start of this step
            collided = true;
        } else {
            float A = relVelx*relVelx + relVely*relVely + relVelz*relVelz;
            if (A > 1e-8f) {
                float B    = 2.0f * (relPos0x*relVelx + relPos0y*relVely + relPos0z*relVelz);
                float disc = B*B - 4.0f*A*C;
                if (disc >= 0.0f) {
                    float t0 = (-B - sqrtf(disc)) / (2.0f * A);
                    if (t0 >= 0.0f && t0 <= dt) {
                        collided = true; // earliest moment of contact falls within this step
                    }
                }
            }
            // A ~ 0: negligible relative velocity and not already overlapping -> never touches this step
        }

        if (collided && otherPos.w > bestEaterMass) {
            bestEaterMass = otherPos.w;
            bestEater     = j;
        }
    }

    if (bestEater != -1) {
        isEaten[tid] = 1;
        atomicAdd(&collisionAccum[bestEater].x, myPos.w);
        atomicAdd(&collisionAccum[bestEater].y, myPos.w * myVel.x);
        atomicAdd(&collisionAccum[bestEater].z, myPos.w * myVel.y);
        atomicAdd(&collisionAccum[bestEater].w, myPos.w * myVel.z);
    }
}

// ---------------------------------------------------------------------------
// Collision Pass 2: Finalize (write-only, each particle owned by one thread)
// ---------------------------------------------------------------------------
// Runs only after Pass 1 fully completes across every block (guaranteed by
// the kernel launch boundary), so every accumulator is fully settled before
// anyone reads it here.
__global__ void finalizeCollisions(float4* positions, float4* velocities,
                                    float4* collisionAccum, int* isEaten, int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    if (isEaten[tid]) {
        positions[tid].w = 0.0f; // dead; render shader discards mass <= 0
        return;
    }

    float4 gain = collisionAccum[tid];
    if (gain.x > 0.0f) {
        float4 myPos = positions[tid];
        float4 myVel = velocities[tid];

        float newMass = myPos.w + gain.x;

        // Mass and momentum conservation across everything absorbed this frame
        myVel.x = (myPos.w * myVel.x + gain.y) / newMass;
        myVel.y = (myPos.w * myVel.y + gain.z) / newMass;
        myVel.z = (myPos.w * myVel.z + gain.w) / newMass;
        myPos.w = newMass;

        positions[tid]  = myPos;
        velocities[tid] = myVel;
    }
}

// Register OpenGL VBO with CUDA
void initCuda(unsigned int VBO_pos, unsigned int VBO_vel) {
    cudaGraphicsGLRegisterBuffer(&vbo_pos_resource, VBO_pos, cudaGraphicsMapFlagsNone);
    cudaGraphicsGLRegisterBuffer(&vbo_vel_resource, VBO_vel, cudaGraphicsMapFlagsNone);

    cudaMalloc(&d_prevPositions,  NUM_PARTICLES * sizeof(float4));
    cudaMalloc(&d_collisionAccum, NUM_PARTICLES * sizeof(float4));
    cudaMalloc(&d_isEaten,        NUM_PARTICLES * sizeof(int));

    std::cout << "[CUDA] Interop and Memory initialized successfully." << std::endl;
}

// Bridge Function called every time step
void runPhysicsStep(float dt) {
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

    // Snapshot positions before integrate() moves them. The swept-sphere
    // collision test needs both the start-of-step and end-of-step position
    // for every particle to catch fast movers that would otherwise tunnel
    // past each other within a single frame.
    cudaMemcpyAsync(d_prevPositions, d_positions, NUM_PARTICLES * sizeof(float4), cudaMemcpyDeviceToDevice);

    nBodyGravity<<<blocksPerGrid, threadsPerBlock>>>(d_positions, d_velocities, dt, NUM_PARTICLES);
    integrate<<<blocksPerGrid, threadsPerBlock>>>(d_positions, d_velocities, dt, NUM_PARTICLES);

    // Collision resolution: two kernel launches, not one. A kernel launch
    // boundary is a real sync point across every block in the grid (unlike
    // __syncthreads(), which only syncs within a block) — that's what makes
    // this race-free for particle counts spanning multiple blocks.
    cudaMemsetAsync(d_collisionAccum, 0, NUM_PARTICLES * sizeof(float4));
    cudaMemsetAsync(d_isEaten,        0, NUM_PARTICLES * sizeof(int));

    detectCollisions<<<blocksPerGrid, threadsPerBlock>>>(d_positions, d_prevPositions, d_velocities,
                                                          d_collisionAccum, d_isEaten, dt, NUM_PARTICLES);
    finalizeCollisions<<<blocksPerGrid, threadsPerBlock>>>(d_positions, d_velocities,
                                                            d_collisionAccum, d_isEaten, NUM_PARTICLES);

    // Unlock VBO so OpenGL can draw it
    cudaGraphicsUnmapResources(1, &vbo_pos_resource, 0);
    cudaGraphicsUnmapResources(1, &vbo_vel_resource, 0);
}

void cleanupCuda() {
    cudaGraphicsUnregisterResource(vbo_pos_resource);
    cudaGraphicsUnregisterResource(vbo_vel_resource);

    cudaFree(d_prevPositions);
    cudaFree(d_collisionAccum);
    cudaFree(d_isEaten);
}