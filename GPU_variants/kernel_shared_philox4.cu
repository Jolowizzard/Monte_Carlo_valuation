#include "kernels.h"
#include <cuda_runtime.h>
#include <curand_kernel.h>


__global__ void kernel_Philox4(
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
    // Creating block of memory in SM memory
    __shared__ float sdata[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float payoff = 0.0f;
    if(idx < numberOfPaths){
        curandStatePhilox4_32_10_t state;
        curand_init(seed, idx, 0, &state);

        float currentMoment = timeInterval * pathLength;
        float stepStdDev = standardDeviation * sqrtf(timeInterval);
        float interestRate = 0.0f;

        int k = 0;
        for (; k < pathLength - 4; k += 4) {
            float4 rnd = curand_normal4(&state);
            interestRate += (rnd.w + rnd.x  + rnd.y + rnd.z) * stepStdDev;
        }
        for(; k < pathLength; k++){

            interestRate += curand_normal(&state) * stepStdDev;
        }


        float drift = (r + 0.5f * standardDeviation * standardDeviation) * currentMoment;
        float actionPrice = initialActionPrice * expf(interestRate - drift);
        payoff = fmaxf(actionPrice - strike, 0.0f);
    }

    sdata[tid] = payoff;
    __syncthreads();

    for(unsigned int s = blockDim.x / 2; s > 0; s >>= 1){
        if(tid < s){
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if(tid == 0){
        atomicAdd(d_sum, sdata[0]);
    }
}

float optionPriceCUDA_Philox4_SharedMem(
    int numberOfPaths,
    int pathLength,
    float initialActionPrice,
    float standardDeviation,
    float timeInterval,
    float strike,
    unsigned long long seed,
    float r
) {
    float* d_sum = nullptr;
    float h_sum = 0.0f;

    cudaMalloc(&d_sum, sizeof(float));
    cudaMemset(d_sum, 0, sizeof(float));

    int threadsPerBlock = 256;
    int blocksPerGrid = (numberOfPaths + threadsPerBlock - 1) / threadsPerBlock;

    kernel_Philox4<<<blocksPerGrid, threadsPerBlock>>>(
        numberOfPaths, pathLength, initialActionPrice, standardDeviation,
        timeInterval, strike, r, seed, d_sum
    );

    cudaDeviceSynchronize();
    cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_sum);

    return h_sum / static_cast<float>(numberOfPaths);
}