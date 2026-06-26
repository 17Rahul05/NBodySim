#include "kernel.cuh"

#include <thrust/device_ptr.h>
#include <thrust/partition.h>
#include <thrust/execution_policy.h>
#include <thrust/tuple.h>
#include <thrust/extrema.h>
#include <thrust/sort.h>
#include <thrust/gather.h>
#include <thrust/transform_reduce.h>

#define BLOCK_SIZE 256

// Global Variables for CUDA Context
cudaGraphicsResource_t vbo_pos_resource; // Bridge to OpenGL Position VBO
cudaGraphicsResource_t vbo_vel_resource; // Bridge to OpenGL Velocity VBO

// Collision Variables
float4* d_collisionAccum = nullptr; // (x,y,z -> momentum in x,y,z :: w -> mass)
int*    d_isEaten        = nullptr;

// Velocity Verlet Variablies
float4* d_accelerations  = nullptr;
bool    g_accelinitial   = false;

// Barbes-Hut Variables
unsigned long long* d_mortonCodes     = nullptr;
int*            d_particleIndices     = nullptr;
float4*         d_sortedPositions     = nullptr;
float4*         d_sortedVelocities    = nullptr;
float4*         d_sortedAccelerations = nullptr;

// flat (1D) structure representing internal nodes of the tree
struct __align__(32) RadixNode {
    // array indices of
    int parent;     // -1 if root
    int leftChild;  // <0 if leaf/particle
    int rightChild; // <0 if leaf/particle

    float  mass;
    float  boundingRadius;
    float3 centerOfMass;
};
RadixNode* d_radixTree   = nullptr; // internal nodes => size = N-1;
int*       d_leafParents = nullptr;
int*       d_nodeFlags   = nullptr;

// Bounding Box Functions
struct BoundingBox {
    float3 min_pt;
    float3 max_pt;
};

struct float4_to_bbox {
    __host__ __device__
    BoundingBox operator()(const float4& p) const {
        BoundingBox b;
        b.min_pt = make_float3(p.x, p.y, p.z);
        b.max_pt = make_float3(p.x, p.y, p.z);
        return b;
    }
};

struct bbox_reducer {
    __host__ __device__
    BoundingBox operator()(const BoundingBox& a, const BoundingBox& b) const {
        BoundingBox res;
        res.min_pt = make_float3(fminf(a.min_pt.x, b.min_pt.x), fminf(a.min_pt.y, b.min_pt.y), fminf(a.min_pt.z, b.min_pt.z));
        res.max_pt = make_float3(fmaxf(a.max_pt.x, b.max_pt.x), fmaxf(a.max_pt.y, b.max_pt.y), fmaxf(a.max_pt.z, b.max_pt.z));
        return res;
    }
};

// Barnes Code functions
// ============================

// Expand 21 bits to 63 bits (padding of 00 between every bit)
__device__ unsigned long long expandBits(unsigned int v) {
    unsigned long long x = v & 0x1FFFFF;
    x = (x | x << 32) & 0x1F00000000FFFFull;
    x = (x | x << 16) & 0x1F0000FF0000FFull;
    x = (x | x << 8)  & 0x100F00F00F00F00Full;
    x = (x | x << 4)  & 0x10C30C30C30C30C3ull;
    x = (x | x << 2)  & 0x1249249249249249ull;
    return x;
}

// Get 64-bit Morton Code (Z-Order Curve) for a 3D Point inside a bounding box
__device__ unsigned long long calculateMortonCode(float4 pos, float3 min_bound, float3 max_bound) {
    float range = fmaxf(max_bound.x - min_bound.x, fmaxf(max_bound.y - min_bound.y, max_bound.z - min_bound.z));
    range = fmaxf(range, 1e-7f);

    // normalize
    float nx = (pos.x - min_bound.x) / range;
    float ny = (pos.y - min_bound.y) / range;
    float nz = (pos.z - min_bound.z) / range;

    // scale to 21 bits
    unsigned int ix = min(max((int)(nx * 2097152.0f), 0), 2097151);
    unsigned int iy = min(max((int)(ny * 2097152.0f), 0), 2097151);
    unsigned int iz = min(max((int)(nz * 2097152.0f), 0), 2097151);

    // interweave bits
    return (expandBits(iz) << 2) | (expandBits(iy) << 1) | expandBits(ix);
}

// assign morton codes
__global__ void assignMortonCodes(const float4* __restrict__ positions, unsigned long long* __restrict__ mortonCodes, int* __restrict__ indices, const float3 min_bound, const float3 max_bound,
                                  const int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    mortonCodes[tid] = calculateMortonCode(__ldg(&positions[tid]), min_bound, max_bound);
    indices[tid] = tid;
}

// LCP (least common prefix) helper function
// returns matching bits between 2 Morton Codes
__device__ int commonPrefix(const int i, const int j, const unsigned long long* __restrict__ codes, const int numParticles) {
    if (i < 0 || i >= numParticles || j < 0 || j >= numParticles) return -1;

    unsigned long long code_i = __ldg(&codes[i]);
    unsigned long long code_j = __ldg(&codes[j]);

    if (code_i == code_j) return 64 + __clz(i ^ j);
    return __clzll(code_i ^ code_j);
}

// Build the connecting nodes
__global__ void buildRadixTree(const unsigned long long* __restrict__ mortonCodes, RadixNode* __restrict__ radixTree, int* __restrict__ leafParents, const int numParticles) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= numParticles - 1) return;

    // get direction for range
    int dir = (commonPrefix(node, node + 1, mortonCodes, numParticles) - commonPrefix(node, node - 1, mortonCodes, numParticles)) > 0 ? 1 : -1;

    // get upper bound for range
    int minPrefix = commonPrefix(node, node - dir, mortonCodes, numParticles);
    int lmax      = 2;
    while (commonPrefix(node, node + lmax * dir, mortonCodes, numParticles) > minPrefix) lmax *= 2;

    // get exact length of range (binary addition)
    int l = 0;
    for (int t = lmax / 2; t >= 1; t /= 2) {
        if (commonPrefix(node, node + (l + t) * dir, mortonCodes, numParticles) > minPrefix) {
            l += t;
        }
    }
    int otherNode = node + l * dir;

    // find split position (using binary search)
    int nodePrefix = commonPrefix(node, otherNode, mortonCodes, numParticles);
    int s = 0;
    int end = l;
    while (s < end) {
        int mid = s + (end - s + 1) / 2;
        if (commonPrefix(node, node + mid * dir, mortonCodes, numParticles) > nodePrefix) {
            s = mid;
        } else {
            end = mid - 1;
        }
    }
    int splitNode = node + s * dir + min(dir, 0);

    // child pointers
    int leftChild  = splitNode;
    int rightChild = splitNode + 1;

    if (min(node, otherNode) == splitNode) {
        radixTree[node].leftChild = -leftChild - 1;
        leafParents[leftChild] = node;
    } else {
        radixTree[node].leftChild   = leftChild;
        radixTree[leftChild].parent = node;
    }

    if (max(node, otherNode) == splitNode + 1) {
        radixTree[node].rightChild = -rightChild - 1;
        leafParents[rightChild] = node;
    } else {
        radixTree[node].rightChild   = rightChild;
        radixTree[rightChild].parent = node;
    }

    if (node == 0) {
        radixTree[0].parent = -1;
    }
}

// Center of Mass calculation
__global__ void calcCenterOfMass(RadixNode* __restrict__ tree, const float4* __restrict__ sortedPos, const int* __restrict__ leafParents, int* __restrict__ nodeFlags, const int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    int currentNode = leafParents[tid];
    while (currentNode != -1) {
        __threadfence();
        int oldVal = atomicAdd(&nodeFlags[currentNode], 1);

        // FIRST CHILD KILLS ITSELF
        if (oldVal == 0) return;

        // ONLY SECOND CHILD REACHES HERE
        int left  = tree[currentNode].leftChild;
        int right = tree[currentNode].rightChild;

        float  radL = 0.0f, radR = 0.0f;
        float  massL, massR;
        float3 posL, posR;

        if (left < 0) {
            int leafIdx = -left - 1;
            float4 lpos = __ldg(&sortedPos[leafIdx]);
            massL = lpos.w;
            posL  = make_float3(lpos.x, lpos.y, lpos.z);
        } else {
            massL = tree[left].mass;
            posL  = tree[left].centerOfMass;
            radL  = tree[left].boundingRadius;
        }

        if (right < 0) {
            int leafIdx = -right - 1;
            float4 rpos = __ldg(&sortedPos[leafIdx]);
            massR = rpos.w;
            posR  = make_float3(rpos.x, rpos.y, rpos.z);
        } else {
            massR = tree[right].mass;
            posR  = tree[right].centerOfMass;
            radR  = tree[right].boundingRadius;
        }

        float  totalMass = massL + massR;
        float3 COM       = make_float3(0.0f, 0.0f, 0.0f);
        if (totalMass > 0.0f) {
            COM.x = (posL.x * massL + posR.x * massR) / totalMass;
            COM.y = (posL.y * massL + posR.y * massR) / totalMass;
            COM.z = (posL.z * massL + posR.z * massR) / totalMass;
        }

        float distL = sqrtf((posL.x - COM.x)*(posL.x - COM.x) + (posL.y - COM.y)*(posL.y - COM.y) + (posL.z - COM.z)*(posL.z - COM.z));
        float distR = sqrtf((posR.x - COM.x)*(posR.x - COM.x) + (posR.y - COM.y)*(posR.y - COM.y) + (posR.z - COM.z)*(posR.z - COM.z));

        tree[currentNode].mass           = totalMass;
        tree[currentNode].centerOfMass   = COM;
        tree[currentNode].boundingRadius = fmaxf(distL + radL, distR + radR);

        currentNode = tree[currentNode].parent;
    }
}

// ============================

// CORE Physics Kernel [O(NlogN)]
__global__ void computeAccelerationBH(const float4* __restrict__ positions, float4* __restrict__ accelerations, const RadixNode* __restrict__ tree, const int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    float4 myPos = positions[tid];
    float3 myAcc = make_float3(0.0f, 0.0f, 0.0f);

    int stack[96]; // max depth = 63 (Morton bits) + 32 (index tiebreaker) + 1 = 96
    int top = 0;
    stack[top++] = 0;

    while (top > 0) {
        int curr = stack[--top];

        if (curr < 0) {
            // Leaf node
            int leafIdx = -curr - 1;
            if (leafIdx != tid) {
                float4 otherPos = positions[leafIdx];
                float3 r        = make_float3(otherPos.x - myPos.x, otherPos.y - myPos.y, otherPos.z - myPos.z);

                float distSqr  = r.x*r.x + r.y*r.y + r.z*r.z + SOFTENING;
                float invDist  = rsqrtf(distSqr);
                float invDist3 = invDist * invDist * invDist;
                float force    = otherPos.w * invDist3;

                myAcc.x += r.x * force;
                myAcc.y += r.y * force;
                myAcc.z += r.z * force;
            }
        }
        else {
            // Internal node
            RadixNode node = tree[curr];
            float3 r       = make_float3(node.centerOfMass.x - myPos.x, node.centerOfMass.y - myPos.y, node.centerOfMass.z - myPos.z);

            float distSqr  = r.x*r.x + r.y*r.y + r.z*r.z + SOFTENING;
            float dist     = sqrtf(distSqr);

            if (node.boundingRadius / dist < THETA) {
                float invDist  = 1.0f / dist;
                float invDist3 = invDist * invDist * invDist;
                float force    = node.mass * invDist3;

                myAcc.x += r.x * force;
                myAcc.y += r.y * force;
                myAcc.z += r.z * force;
            } else {
                stack[top++] = node.leftChild;
                stack[top++] = node.rightChild;
            }
        }
    }

    accelerations[tid] = make_float4(myAcc.x, myAcc.y, myAcc.z, 0.0f);
}

// Velocity Verlet Integrator (Phase 1) 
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

// Velocity Verlet Integrator (Phase 2) 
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

__global__ void detectCollisionsBH(const float4* __restrict__ positions, const float4* __restrict__ velocities, float4* __restrict__ collisionAccum, int* __restrict__ isEaten,
                                   const RadixNode* __restrict__ tree, const int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;
    if (isEaten[tid]) return;

    float4 myPos  = positions[tid];
    float  myMass = myPos.w;
    if (myMass <= 0.0f) return;
    float myRadius = cbrtf(myMass) * SCALE_FACTOR;

    int stack[96]; // max depth = 63 (Morton bits) + 32 (index tiebreaker) + 1 = 96
    int top = 0;
    stack[top++] = 0;

    while (top > 0) {
        int curr = stack[--top];

        if (curr < 0) {
            int leafIdx = -curr - 1;
            if (leafIdx != tid && !isEaten[leafIdx]) {
                float4 otherPos  = positions[leafIdx];
                float  otherMass = otherPos.w;
                if (otherMass > 0.0f) {
                    float otherRadius = cbrtf(otherMass) * SCALE_FACTOR;

                    float dx = otherPos.x - myPos.x;
                    float dy = otherPos.y - myPos.y;
                    float dz = otherPos.z - myPos.z;

                    float distSqr = dx*dx + dy*dy + dz*dz;
                    float minDist = myRadius + otherRadius;

                    if (distSqr < minDist * minDist) {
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
        }
        else {
            RadixNode node = tree[curr];
            float dx = node.centerOfMass.x - myPos.x;
            float dy = node.centerOfMass.y - myPos.y;
            float dz = node.centerOfMass.z - myPos.z;
            float dist = sqrtf(dx*dx + dy*dy + dz*dz);

            if (dist < (myRadius + node.boundingRadius)) {
                stack[top++] = node.leftChild;
                stack[top++] = node.rightChild;
            }
        }
    }
}

__global__ void finalizeCollisions(float4* __restrict__ positions, float4* __restrict__ velocities, const float4* __restrict__ collisionAccum, const int* __restrict__ isEaten,
                                   const int numParticles) {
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

// Register OpenGL VBO with CUDA
void initCuda(const unsigned int VBO_pos, const unsigned int VBO_vel) {
    cudaGraphicsGLRegisterBuffer(&vbo_pos_resource, VBO_pos, cudaGraphicsMapFlagsNone);
    cudaGraphicsGLRegisterBuffer(&vbo_vel_resource, VBO_vel, cudaGraphicsMapFlagsNone);

    cudaMalloc(&d_collisionAccum,      NUM_PARTICLES * sizeof(float4));
    cudaMalloc(&d_accelerations,       NUM_PARTICLES * sizeof(float4));
    cudaMalloc(&d_isEaten,             NUM_PARTICLES * sizeof(int));
    cudaMalloc(&d_mortonCodes,         NUM_PARTICLES * sizeof(unsigned long long));
    cudaMalloc(&d_particleIndices,     NUM_PARTICLES * sizeof(int));
    cudaMalloc(&d_sortedPositions,     NUM_PARTICLES * sizeof(float4));
    cudaMalloc(&d_sortedVelocities,    NUM_PARTICLES * sizeof(float4));
    cudaMalloc(&d_sortedAccelerations, NUM_PARTICLES * sizeof(float4));
    cudaMalloc(&d_leafParents,         NUM_PARTICLES * sizeof(int));
    cudaMalloc(&d_nodeFlags,           (NUM_PARTICLES - 1) * sizeof(int));
    cudaMalloc(&d_radixTree,           (NUM_PARTICLES - 1) * sizeof(RadixNode));

    cudaMemset(d_accelerations, 0, NUM_PARTICLES * sizeof(float4));

    std::cout << "[CUDA] Interop and Memory initialized successfully." << std::endl;
}

// Barnes - Tree builder
void buildBarnesHut(float4* __restrict__ d_positions, float4* __restrict__ d_velocities, const int numParticles) {
    if (numParticles <= 1) return;

    thrust::device_ptr<float4> dev_pos(d_positions);
    thrust::device_ptr<float4> dev_vel(d_velocities);
    thrust::device_ptr<float4> dev_acc(d_accelerations);

    // Bounding Box of galaxy
    BoundingBox init_box;
    init_box.min_pt = make_float3( 1e9f,  1e9f,  1e9f);
    init_box.max_pt = make_float3(-1e9f, -1e9f, -1e9f);

    BoundingBox bounds = thrust::transform_reduce(
        dev_pos, dev_pos + numParticles,
        float4_to_bbox(),
        init_box,
        bbox_reducer()
    );

    // Assign morton codes
    int threadsPerBlock = BLOCK_SIZE;
    int blocksPerGrid   = (numParticles + threadsPerBlock - 1) / threadsPerBlock;

    assignMortonCodes<<<blocksPerGrid, threadsPerBlock>>>(
        d_positions, d_mortonCodes, d_particleIndices,
        bounds.min_pt, bounds.max_pt, numParticles
    );

    // Sort by Morton Codes (group particles by spatial distance)
    thrust::device_ptr<unsigned long long> dev_keys(d_mortonCodes);
    thrust::device_ptr<int>                dev_vals(d_particleIndices);
    thrust::sort_by_key(thrust::device, dev_keys, dev_keys + numParticles, dev_vals);

    // Reorder physical memory to match spatial layout
    thrust::device_ptr<float4> dev_sorted_pos(d_sortedPositions);
    thrust::device_ptr<float4> dev_sorted_vel(d_sortedVelocities);
    thrust::device_ptr<float4> dev_sorted_acc(d_sortedAccelerations);
    thrust::gather(thrust::device, dev_vals, dev_vals + numParticles, dev_pos, dev_sorted_pos);
    thrust::gather(thrust::device, dev_vals, dev_vals + numParticles, dev_vel, dev_sorted_vel);
    thrust::gather(thrust::device, dev_vals, dev_vals + numParticles, dev_acc, dev_sorted_acc);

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
    cudaMemcpyAsync(d_accelerations, d_sortedAccelerations, numParticles * sizeof(float4), cudaMemcpyDeviceToDevice);
}

// Bridge Function called every time step
void runPhysicsStep(const float dt, const int activeParticles) {
    if (activeParticles <= 1) return;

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
        buildBarnesHut(d_positions, d_velocities, activeParticles);
        computeAccelerationBH <<<blocksPerGrid, threadsPerBlock>>> (
            d_positions, d_accelerations, d_radixTree, activeParticles
        );
        g_accelinitial = true;
    }

    halfStepVelocity      <<<blocksPerGrid, threadsPerBlock>>> (d_positions, d_velocities, d_accelerations, dt, activeParticles);
    
    buildBarnesHut(d_positions, d_velocities, activeParticles);
    computeAccelerationBH <<<blocksPerGrid, threadsPerBlock>>> (d_positions, d_accelerations, d_radixTree, activeParticles);
    syncVelocity          <<<blocksPerGrid, threadsPerBlock>>> (d_velocities, d_accelerations, dt, activeParticles);

    cudaMemsetAsync       (d_collisionAccum, 0, activeParticles * sizeof(float4));
    cudaMemsetAsync       (d_isEaten, 0, activeParticles * sizeof(int));
    detectCollisionsBH    <<<blocksPerGrid, threadsPerBlock>>> (d_positions, d_velocities, d_collisionAccum, d_isEaten, d_radixTree, activeParticles);
    finalizeCollisions    <<<blocksPerGrid, threadsPerBlock>>> (d_positions, d_velocities, d_collisionAccum, d_isEaten, activeParticles);

    // Unlock VBO so OpenGL can draw it
    cudaGraphicsUnmapResources(1, &vbo_pos_resource, 0);
    cudaGraphicsUnmapResources(1, &vbo_vel_resource, 0);
}


// GC FUNCTIONS
// ========================================
// Return new number of active particles
int compactParticles(float4* d_positions, float4* d_velocities, int currentNumParticles) {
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
    cudaFree(d_sortedAccelerations);
    cudaFree(d_radixTree);
    cudaFree(d_leafParents);
    cudaFree(d_nodeFlags);
}