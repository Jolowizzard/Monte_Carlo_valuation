#pragma once
#include <string>

using CudaKernelFn = float(*)(int, int, float, float, float, float, unsigned long long, float);

struct KernelVariant {
    std::string name;
    CudaKernelFn fn;
};

// Baseline variant - global atomic add, currand
float optionPriceCUDA_Baseline(
    int numberOfPaths,
    int pathLength,
    float initialActionPrice,
    float standardDeviation,
    float timeInterval,
    float strike,
    unsigned long long seed,
    float r = 0.0f
);

// Memory optimized variant - add to SM memmory
float optionPriceCUDA_SharedMem(
    int numberOfPaths,
    int pathLength,
    float initialActionPrice,
    float standardDeviation,
    float timeInterval,
    float strike,
    unsigned long long seed,
    float r = 0.0f
);

// Memory and lighter random number generator fitting in registers
float optionPriceCUDA_Philox_SharedMem(
    int numberOfPaths,
    int pathLength,
    float initialActionPrice,
    float standardDeviation,
    float timeInterval,
    float strike,
    unsigned long long seed,
    float r = 0.0f 
);

// Using full potential of Philox generator - 1 generation four numbers
float optionPriceCUDA_Philox4_SharedMem(
    int numberOfPaths,
    int pathLength,
    float initialActionPrice,
    float standardDeviation,
    float timeInterval,
    float strike,
    unsigned long long seed,
    float r = 0.0f 
);

float optionPriceCUDA_GridStride(
    int numberOfPaths,
    int pathLength,
    float initialActionPrice,
    float standardDeviation,
    float timeInterval,
    float strike,
    unsigned long long seed,
    float r
);