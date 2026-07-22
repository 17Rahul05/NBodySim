#pragma once
#include "Types.cuh"
#include "PhysicsConstants.h"
#include <cuda_runtime.h>

namespace Physics {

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

__device__ inline unsigned long long expandBits(unsigned int v) {
    unsigned long long x = v & 0x1FFFFF;
    x = (x | x << 32) & 0x1F00000000FFFFull;
    x = (x | x << 16) & 0x1F0000FF0000FFull;
    x = (x | x << 8)  & 0x100F00F00F00F00Full;
    x = (x | x << 4)  & 0x10C30C30C30C30C3ull;
    x = (x | x << 2)  & 0x1249249249249249ull;
    return x;
}

__device__ inline unsigned long long calculateMortonCode(float4 pos, float3 min_bound, float3 max_bound) {
    if (pos.w <= 0.0f) return 0xFFFFFFFFFFFFFFFFull;
    float range = fmaxf(max_bound.x - min_bound.x, fmaxf(max_bound.y - min_bound.y, max_bound.z - min_bound.z));
    range = fmaxf(range, 1e-7f);

    float nx = (pos.x - min_bound.x) / range;
    float ny = (pos.y - min_bound.y) / range;
    float nz = (pos.z - min_bound.z) / range;

    unsigned int ix = min(max((int)(nx * 2097152.0f), 0), 2097151);
    unsigned int iy = min(max((int)(ny * 2097152.0f), 0), 2097151);
    unsigned int iz = min(max((int)(nz * 2097152.0f), 0), 2097151);

    return (expandBits(iz) << 2) | (expandBits(iy) << 1) | expandBits(ix);
}

__global__ void assignMortonCodes(const float4* __restrict__ positions, unsigned long long* __restrict__ mortonCodes, int* __restrict__ indices, const float3 min_bound, const float3 max_bound, const int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    mortonCodes[tid] = calculateMortonCode(__ldg(&positions[tid]), min_bound, max_bound);
    indices[tid] = tid;
}

__device__ inline int commonPrefix(const int i, const int j, const unsigned long long* __restrict__ codes, const int numParticles) {
    if (i < 0 || i >= numParticles || j < 0 || j >= numParticles) return -1;

    unsigned long long code_i = __ldg(&codes[i]);
    unsigned long long code_j = __ldg(&codes[j]);

    if (code_i == code_j) return 64 + __clz(i ^ j);
    return __clzll(code_i ^ code_j);
}

__global__ void buildRadixTree(const unsigned long long* __restrict__ mortonCodes, RadixNode* __restrict__ radixTree, int* __restrict__ leafParents, const int numParticles) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= numParticles - 1) return;

    int dir = (commonPrefix(node, node + 1, mortonCodes, numParticles) - commonPrefix(node, node - 1, mortonCodes, numParticles)) > 0 ? 1 : -1;
    int minPrefix = commonPrefix(node, node - dir, mortonCodes, numParticles);
    
    int lmax = 2;
    while (commonPrefix(node, node + lmax * dir, mortonCodes, numParticles) > minPrefix) lmax *= 2;

    int l = 0;
    for (int t = lmax / 2; t >= 1; t /= 2) {
        if (commonPrefix(node, node + (l + t) * dir, mortonCodes, numParticles) > minPrefix) {
            l += t;
        }
    }
    int otherNode = node + l * dir;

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

__global__ void calcCenterOfMass(RadixNode* __restrict__ tree, const float4* __restrict__ sortedPos, const int* __restrict__ leafParents, int* __restrict__ nodeFlags, const int numParticles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    int currentNode = leafParents[tid];
    while (currentNode != -1) {
        __threadfence();
        int oldVal = atomicAdd(&nodeFlags[currentNode], 1);

        if (oldVal == 0) return;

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

__global__ void computeAccelerationBH(const float4* __restrict__ positions, float4* __restrict__ accelerations, const RadixNode* __restrict__ tree, const int numParticles, const float softening) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    float4 myPos = __ldg(&positions[tid]);
    float3 myAcc = make_float3(0.0f, 0.0f, 0.0f);

    int stack[128]; 
    int top = 0;
    stack[top++] = 0;

    while (top > 0) {
        int curr = stack[--top];

        if (curr < 0) {
            int leafIdx = -curr - 1;
            if (leafIdx != tid) {
                float4 otherPos = __ldg(&positions[leafIdx]);
                float3 r        = make_float3(otherPos.x - myPos.x, otherPos.y - myPos.y, otherPos.z - myPos.z);

                float distSqr  = r.x*r.x + r.y*r.y + r.z*r.z + softening;
                float invDist  = rsqrtf(distSqr);
                float invDist3 = invDist * invDist * invDist;
                float force    = otherPos.w * invDist3;

                myAcc.x += r.x * force;
                myAcc.y += r.y * force;
                myAcc.z += r.z * force;
            }
        }
        else {
            RadixNode node = tree[curr];
            if (node.mass <= 0.0f) continue;
            float3 r       = make_float3(node.centerOfMass.x - myPos.x, node.centerOfMass.y - myPos.y, node.centerOfMass.z - myPos.z);

            float distSqr  = r.x*r.x + r.y*r.y + r.z*r.z + softening;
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

} // namespace Physics
