#pragma once
#include "Types.cuh"
#include "PhysicsConstants.h"
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/partition.h>
#include <thrust/execution_policy.h>
#include <thrust/tuple.h>

namespace Physics {

__global__ void halfStepVelocity(float4* __restrict__ positions, float4* __restrict__ velocities, const float4* __restrict__ d_accelerations, const float dt, const int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    float4 myPos = positions[tid];
    float4 myVel = velocities[tid];
    float4 myAcc = d_accelerations[tid];

    myVel.x += myAcc.x * G * dt * 0.5f;
    myVel.y += myAcc.y * G * dt * 0.5f;
    myVel.z += myAcc.z * G * dt * 0.5f;
    myPos.x += myVel.x * dt;
    myPos.y += myVel.y * dt;
    myPos.z += myVel.z * dt;

    positions[tid] = myPos;
    velocities[tid] = myVel;
}

__global__ void syncVelocity(float4* __restrict__ velocities, const float4* __restrict__ d_accelerations, const float dt, const int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    float4 myVel = velocities[tid];
    float4 myAcc = d_accelerations[tid];

    myVel.x += myAcc.x * G * dt * 0.5f;
    myVel.y += myAcc.y * G * dt * 0.5f;
    myVel.z += myAcc.z * G * dt * 0.5f;

    velocities[tid] = myVel;
}

// Garbage Collection
inline int compactParticles(float4* d_positions, float4* d_velocities, float4* d_collisionAccum, float4* d_accelerations, int* d_isEaten, int currentNumParticles) {
    thrust::device_ptr<float4>                dev_pos(d_positions);
    thrust::device_ptr<float4>                dev_vel(d_velocities);
    thrust::device_ptr<float4>                dev_colAcc(d_collisionAccum);
    thrust::device_ptr<float4>                dev_Accel(d_accelerations);
    thrust::device_ptr<int>                   dev_dead(d_isEaten);

    auto start_it = thrust::make_zip_iterator(thrust::make_tuple(dev_pos, dev_vel, dev_colAcc, dev_Accel, dev_dead));
    auto end_it   = start_it + currentNumParticles;

    auto new_end_it = thrust::partition(thrust::device, start_it, end_it,
        [] __device__ (const thrust::tuple<float4, float4, float4, float4, int>& t) {
            return thrust::get<0>(t).w > 0.0f;
        }
    );

    return new_end_it - start_it;
}

} // namespace Physics
