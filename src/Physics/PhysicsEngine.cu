#include "Physics/PhysicsEngine.cuh"
#include "Physics/Types.cuh"
#include "Physics/BHTree.cuh"
#include "Physics/Collisions.cuh"
#include "Physics/Integrator.cuh"

#include <cuda_gl_interop.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/gather.h>
#include <thrust/transform_reduce.h>
#include <iostream>

using namespace Physics;

// Global Variables for CUDA Context
cudaGraphicsResource_t vbo_pos_resource;
cudaGraphicsResource_t vbo_vel_resource;

float4* d_collisionAccum = nullptr;
int*    d_isEaten        = nullptr;
float4* d_accelerations  = nullptr;
bool    g_accelinitial   = false;

unsigned long long* d_mortonCodes     = nullptr;
int*            d_particleIndices     = nullptr;
float4*         d_sortedPositions     = nullptr;
float4*         d_sortedVelocities    = nullptr;

RadixNode* d_radixTree   = nullptr;
int*       d_leafParents = nullptr;
int*       d_nodeFlags   = nullptr;

float g_softening = 1.5f;

void initCuda(const unsigned int VBO_pos, const unsigned int VBO_vel, int maxParticles, float softening) {
    g_softening = softening;
    cudaGraphicsGLRegisterBuffer(&vbo_pos_resource, VBO_pos, cudaGraphicsMapFlagsNone);
    cudaGraphicsGLRegisterBuffer(&vbo_vel_resource, VBO_vel, cudaGraphicsMapFlagsNone);

    cudaMalloc(&d_collisionAccum,      maxParticles * sizeof(float4));
    cudaMalloc(&d_accelerations,       maxParticles * sizeof(float4));
    cudaMalloc(&d_isEaten,             maxParticles * sizeof(int));
    cudaMalloc(&d_mortonCodes,         maxParticles * sizeof(unsigned long long));
    cudaMalloc(&d_particleIndices,     maxParticles * sizeof(int));
    cudaMalloc(&d_sortedPositions,     maxParticles * sizeof(float4));
    cudaMalloc(&d_sortedVelocities,    maxParticles * sizeof(float4));
    cudaMalloc(&d_leafParents,         maxParticles * sizeof(int));
    cudaMalloc(&d_nodeFlags,           (maxParticles - 1) * sizeof(int));
    cudaMalloc(&d_radixTree,           (maxParticles - 1) * sizeof(RadixNode));

    cudaMemset(d_accelerations, 0, maxParticles * sizeof(float4));

    std::cout << "[CUDA] Interop and Memory initialized successfully." << std::endl;
}

void buildBarnesHut(float4* __restrict__ d_positions, float4* __restrict__ d_velocities, const int numParticles) {
    if (numParticles <= 1) return;

    thrust::device_ptr<float4> dev_pos(d_positions);
    thrust::device_ptr<float4> dev_vel(d_velocities);

    BoundingBox init_box;
    init_box.min_pt = make_float3( 1e9f,  1e9f,  1e9f);
    init_box.max_pt = make_float3(-1e9f, -1e9f, -1e9f);

    BoundingBox bounds = thrust::transform_reduce(
        dev_pos, dev_pos + numParticles,
        float4_to_bbox(),
        init_box,
        bbox_reducer()
    );

    int threadsPerBlock = BLOCK_SIZE;
    int blocksPerGrid   = (numParticles + threadsPerBlock - 1) / threadsPerBlock;

    assignMortonCodes<<<blocksPerGrid, threadsPerBlock>>>(
        d_positions, d_mortonCodes, d_particleIndices,
        bounds.min_pt, bounds.max_pt, numParticles
    );

    thrust::device_ptr<unsigned long long> dev_keys(d_mortonCodes);
    thrust::device_ptr<int>                dev_vals(d_particleIndices);
    thrust::sort_by_key(thrust::device, dev_keys, dev_keys + numParticles, dev_vals);

    thrust::device_ptr<float4> dev_sorted_pos(d_sortedPositions);
    thrust::device_ptr<float4> dev_sorted_vel(d_sortedVelocities);
    thrust::gather(thrust::device, dev_vals, dev_vals + numParticles, dev_pos, dev_sorted_pos);
    thrust::gather(thrust::device, dev_vals, dev_vals + numParticles, dev_vel, dev_sorted_vel);

    int treeThreads = BLOCK_SIZE;
    int treeBlocks  = (numParticles - 1 + treeThreads - 1) / treeThreads;

    buildRadixTree<<<treeBlocks, treeThreads>>>(
        (unsigned long long*)thrust::raw_pointer_cast(dev_keys),
        d_radixTree, d_leafParents, numParticles
    );

    cudaMemset(d_nodeFlags, 0, (numParticles - 1) * sizeof(int));
    int comThreads = BLOCK_SIZE;
    int comBlocks = (numParticles + comThreads - 1) / comThreads;

    calcCenterOfMass<<<comBlocks, comThreads>>>(
        d_radixTree, d_sortedPositions, d_leafParents,
        d_nodeFlags, numParticles
    );

    cudaMemcpyAsync(d_positions,     d_sortedPositions,     numParticles * sizeof(float4), cudaMemcpyDeviceToDevice);
    cudaMemcpyAsync(d_velocities,    d_sortedVelocities,    numParticles * sizeof(float4), cudaMemcpyDeviceToDevice);
}

void runPhysicsStep(const float dt, const int activeParticles) {
    if (activeParticles <= 1) return;

    float4* d_positions;
    float4* d_velocities;
    size_t num_bytes;

    cudaGraphicsMapResources(1, &vbo_pos_resource, 0);
    cudaGraphicsResourceGetMappedPointer((void**)&d_positions, &num_bytes, vbo_pos_resource);
    cudaGraphicsMapResources(1, &vbo_vel_resource, 0);
    cudaGraphicsResourceGetMappedPointer((void**)&d_velocities, &num_bytes, vbo_vel_resource);

    int threadsPerBlock = BLOCK_SIZE;
    int blocksPerGrid   = (activeParticles + threadsPerBlock - 1) / threadsPerBlock;

    if (!g_accelinitial) {
        buildBarnesHut(d_positions, d_velocities, activeParticles);
        computeAccelerationBH <<<blocksPerGrid, threadsPerBlock>>> (
            d_positions, d_accelerations, d_radixTree, activeParticles, g_softening
        );
        g_accelinitial = true;
    }

    halfStepVelocity      <<<blocksPerGrid, threadsPerBlock>>> (d_positions, d_velocities, d_accelerations, dt, activeParticles);
    
    buildBarnesHut(d_positions, d_velocities, activeParticles);
    computeAccelerationBH <<<blocksPerGrid, threadsPerBlock>>> (d_positions, d_accelerations, d_radixTree, activeParticles, g_softening);
    syncVelocity          <<<blocksPerGrid, threadsPerBlock>>> (d_velocities, d_accelerations, dt, activeParticles);

    cudaMemsetAsync       (d_collisionAccum, 0, activeParticles * sizeof(float4));
    cudaMemsetAsync       (d_isEaten, 0, activeParticles * sizeof(int));
    detectCollisionsTree  <<<blocksPerGrid, threadsPerBlock>>> (d_positions, d_velocities, d_collisionAccum, d_isEaten, d_radixTree, activeParticles);
    finalizeCollisions    <<<blocksPerGrid, threadsPerBlock>>> (d_positions, d_velocities, d_collisionAccum, d_isEaten, activeParticles);

    cudaGraphicsUnmapResources(1, &vbo_pos_resource, 0);
    cudaGraphicsUnmapResources(1, &vbo_vel_resource, 0);
}

void runGC(int& activeParticles) {
    float4* d_positions;
    float4* d_velocities;
    size_t num_bytes;

    cudaGraphicsMapResources(1, &vbo_pos_resource, 0);
    cudaGraphicsResourceGetMappedPointer((void**)&d_positions, &num_bytes, vbo_pos_resource);
    cudaGraphicsMapResources(1, &vbo_vel_resource, 0);
    cudaGraphicsResourceGetMappedPointer((void**)&d_velocities, &num_bytes, vbo_vel_resource);

    activeParticles = compactParticles(d_positions, d_velocities, d_collisionAccum, d_accelerations, d_isEaten, activeParticles);

    cudaGraphicsUnmapResources(1, &vbo_pos_resource, 0);
    cudaGraphicsUnmapResources(1, &vbo_vel_resource, 0);
}

void cleanupCuda() {
    cudaGraphicsUnregisterResource(vbo_pos_resource);
    cudaGraphicsUnregisterResource(vbo_vel_resource);

    cudaFree(d_collisionAccum);
    cudaFree(d_accelerations);
    cudaFree(d_isEaten);
    cudaFree(d_mortonCodes);
    cudaFree(d_particleIndices);
    cudaFree(d_sortedPositions);
    cudaFree(d_sortedVelocities);
    cudaFree(d_radixTree);
    cudaFree(d_leafParents);
    cudaFree(d_nodeFlags);
}
