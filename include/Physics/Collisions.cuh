#pragma once
#include "Types.cuh"
#include "PhysicsConstants.h"
#include <cuda_runtime.h>

namespace Physics {

__global__ void detectCollisionsTree(
    const float4* __restrict__ positions, 
    const float4* __restrict__ velocities, 
    float4* __restrict__ collisionAccum, 
    int* __restrict__ isEaten, 
    const RadixNode* __restrict__ tree, 
    const int numParticles
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;
    if (isEaten[tid]) return;

    float4 myPos  = __ldg(&positions[tid]);
    float  myMass = myPos.w;
    if (myMass <= 0.0f) return;
    
    float myRadius = cbrtf(myMass) * SCALE_FACTOR;

    int stack[128];
    int top = 0;
    stack[top++] = 0;

    while (top > 0) {
        int curr = stack[--top];

        if (curr < 0) {
            int leafIdx = -curr - 1;
            if (leafIdx != tid && !isEaten[leafIdx]) {
                float4 otherPos  = __ldg(&positions[leafIdx]);
                float  otherMass = otherPos.w;
                if (otherMass > 0.0f) {
                    float otherRadius = cbrtf(otherMass) * SCALE_FACTOR;
                    float dx = otherPos.x - myPos.x;
                    float dy = otherPos.y - myPos.y;
                    float dz = otherPos.z - myPos.z;
                    float distSqr = dx*dx + dy*dy + dz*dz;
                    float minDist = myRadius + otherRadius;

                    if (distSqr < minDist * minDist) {
                        // Tie breaking so only one particle eats the other
                        if (myMass > otherMass || (myMass == otherMass && tid < leafIdx)) {
                            if (atomicExch(&isEaten[leafIdx], 1) == 0) {
                                float4 otherVel = velocities[leafIdx];
                                atomicAdd(&collisionAccum[tid].x, otherVel.x * otherMass);
                                atomicAdd(&collisionAccum[tid].y, otherVel.y * otherMass);
                                atomicAdd(&collisionAccum[tid].z, otherVel.z * otherMass);
                                atomicAdd(&collisionAccum[tid].w, otherMass);
                            }
                        }
                    }
                }
            }
        } else {
            RadixNode node = tree[curr];
            if (node.mass <= 0.0f) continue;
            
            float dx = node.centerOfMass.x - myPos.x;
            float dy = node.centerOfMass.y - myPos.y;
            float dz = node.centerOfMass.z - myPos.z;
            float dist = sqrtf(dx*dx + dy*dy + dz*dz);
            
            // The maximum possible physical radius of any single particle within this node
            // is bounded by assuming all mass in the node belongs to a single particle.
            float maxNodeParticleRadius = cbrtf(node.mass) * SCALE_FACTOR;
            
            // If our collision sphere intersects the node's bounding volume + the max possible particle size,
            // we must traverse its children.
            if (dist < myRadius + maxNodeParticleRadius + node.boundingRadius) {
                stack[top++] = node.leftChild;
                stack[top++] = node.rightChild;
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
