#include "kernels.h"
#include "cuda_utils.cuh"
#include <cuda_runtime.h>
#include <curand_kernel.h>

__global__ void kernel_Baseline(
    int numberOfPaths,
    int pathLength,
    float initialActionPrice,
    float standardDeviation,
    float timeInterval,
    float strike,
    float r,
    unsigned long long seed,
    float* d_sum
){
    // Calculating thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numberOfPaths) return;

    // Setting up generator based on seed and Id, so every thread is different
    curandState state;
    curand_init(seed, idx, 0, &state);

    float currentMoment = timeInterval * pathLength;
    float stepStdDev = standardDeviation * sqrtf(timeInterval);
    float interestRate = 0.0f;

    for (int k = 0; k < pathLength; k++) {
        // Generating random number using curand (takes time)
        interestRate += curand_normal(&state) * stepStdDev;
    }

    float drift = interestRate - (r + (0.5f * (standardDeviation * standardDeviation))) * currentMoment;
    float actionPrice = initialActionPrice * expf(drift);
    float payoff = fmaxf(actionPrice - strike, 0.0f);

    // Add to VRAM (takes time)
    atomicAdd(d_sum, payoff);
}


float optionPriceCUDA_Baseline(
    int numberOfPaths,
    int pathLength,
    float initialActionPrice,
    float standardDeviation,
    float timeInterval,
    float strike,
    unsigned long long seed,
    float r
){
    float* d_sum = nullptr; // device sum - adress in RAM to GPU VRAM, where value is stored. Dereferention will couse Segmentation fault
    float h_sum = 0.0f;

    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));

    // Standard number of threads per block
    int threadsPerBlock = 256;
    int blocksPerGrid = (numberOfPaths + threadsPerBlock - 1) / threadsPerBlock;

    kernel_Baseline<<<blocksPerGrid, threadsPerBlock>>>(
        numberOfPaths, pathLength, initialActionPrice, standardDeviation, timeInterval, 
        strike, r, seed, d_sum
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize()); // Wait for every thread to finish working

    CUDA_CHECK(cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_sum));

    return h_sum / static_cast<float>(numberOfPaths);
}