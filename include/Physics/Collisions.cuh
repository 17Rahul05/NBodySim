#pragma once
#include "Types.cuh"
#include "PhysicsConstants.h"
#include <cuda_runtime.h>

namespace Physics {

constexpr int COLLISION_WINDOW = 256;

__global__ void detectCollisionsSorted(const float4* __restrict__ positions, const float4* __restrict__ velocities, float4* __restrict__ collisionAccum, int* __restrict__ isEaten, const int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;
    if (isEaten[tid]) return;

    float4 myPos  = positions[tid];
    float  myMass = myPos.w;
    if (myMass <= 0.0f) return;
    float myRadius = cbrtf(myMass) * SCALE_FACTOR;

    int start = max(0, tid - COLLISION_WINDOW);
    int end   = min(numParticles - 1, tid + COLLISION_WINDOW);

    for (int j = start; j <= end; ++j) {
        if (j == tid) continue;
        if (isEaten[j]) continue;

        float4 otherPos  = __ldg(&positions[j]);
        float  otherMass = otherPos.w;
        if (otherMass <= 0.0f) continue;

        float otherRadius = cbrtf(otherMass) * SCALE_FACTOR;
        float dx = otherPos.x - myPos.x;
        float dy = otherPos.y - myPos.y;
        float dz = otherPos.z - myPos.z;
        float distSqr = dx*dx + dy*dy + dz*dz;
        float minDist = myRadius + otherRadius;

        if (distSqr < minDist * minDist) {
            if (myMass > otherMass || (myMass == otherMass && tid < j)) {
                if (atomicExch(&isEaten[j], 1) == 0) {
                    float4 otherVel = velocities[j];
                    atomicAdd(&collisionAccum[tid].x, otherVel.x * otherMass);
                    atomicAdd(&collisionAccum[tid].y, otherVel.y * otherMass);
                    atomicAdd(&collisionAccum[tid].z, otherVel.z * otherMass);
                    atomicAdd(&collisionAccum[tid].w, otherMass);
                }
            }
        }
    }
}

__global__ void finalizeCollisions(float4* __restrict__ positions, float4* __restrict__ velocities, const float4* __restrict__ collisionAccum, const int* __restrict__ isEaten, const int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    if (__ldg(&isEaten[tid])) {
        positions[tid].w = 0.0f;
        return;
    }

    float4 gain = __ldg(&collisionAccum[tid]);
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

} // namespace Physics
