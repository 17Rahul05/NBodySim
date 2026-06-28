#pragma once
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

namespace Physics {

struct __align__(32) RadixNode {
    // array indices of
    int parent;     // -1 if root
    int leftChild;  // <0 if leaf/particle
    int rightChild; // <0 if leaf/particle

    float  mass;
    float  boundingRadius;
    float3 centerOfMass;
};

struct BoundingBox {
    float3 min_pt;
    float3 max_pt;
};

}
