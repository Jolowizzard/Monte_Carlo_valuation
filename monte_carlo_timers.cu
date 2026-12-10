#include <iostream>
#include <cmath>
#include <string>
#include <random>
#include <chrono>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include "kernels.h"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "Blad CUDA w " << __FILE__ << ":" << __LINE__ \
                      << " - " << cudaGetErrorString(err) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

__global__ void monteCarloEuropeanKernel(
    int numberOfPaths,
    int pathLength,
    float initialActionPrice,
    float standardDeviation,
    float timeInterval,
    float strike,
    float r,
    unsigned long long seed,
    float* d_sum
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numberOfPaths) return;

    curandState state;
    curand_init(seed, idx, 0, &state);

    float currentMoment = timeInterval * pathLength;
    float stepStdDev = standardDeviation * sqrtf(timeInterval);
    float interestRate = 0.0f;

    for (int k = 0; k < pathLength; k++) {
        interestRate += curand_normal(&state) * stepStdDev;
    }

    float drift = (r + 0.5f * standardDeviation * standardDeviation) * currentMoment;
    float actionPrice = initialActionPrice * expf(interestRate - drift);
    float payoff = fmaxf(actionPrice - strike, 0.0f);

    atomicAdd(d_sum, payoff);
}

float optionPriceEuropeanCUDA(
    const int numberOfPaths,
    const int pathLength,
    const float initialActionPrice,
    const float standardDeviation,
    const float timeInterval,
    const float strike,
    unsigned long long seed,
    float r = 0.0f
) {
    float* d_sum = nullptr;
    float h_sum = 0.0f;

    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));

    int threadsPerBlock = 256;
    int blocksPerGrid = (numberOfPaths + threadsPerBlock - 1) / threadsPerBlock;

    monteCarloEuropeanKernel<<<blocksPerGrid, threadsPerBlock>>>(
        numberOfPaths, pathLength, initialActionPrice, standardDeviation,
        timeInterval, strike, r, seed, d_sum
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_sum));

    return h_sum / static_cast<float>(numberOfPaths);
}

float optionPriceEuropianCPU(
    const int numberOfPaths,
    const int pathLength,
    const float initialActionPrice,
    const float standardDeviation,
    const float timeInterval,
    const float strike,
    std::mt19937& gen,
    float r = 0.0f
) {
    float currentMoment = timeInterval * pathLength;
    float sum = 0.0f;
    std::normal_distribution<float> dist(0.0f, standardDeviation * std::sqrt(timeInterval));

    for (int i = 0; i < numberOfPaths; i++) {
        float interestRate = 0.0f;
        for (int k = 0; k < pathLength; k++) {
            interestRate += dist(gen);
        }
        float actionPrice = initialActionPrice * std::exp(
            interestRate - ((r + (standardDeviation * standardDeviation) / 2.0f) * currentMoment)
        );
        sum += std::max(actionPrice - strike, 0.0f);
    }
    return sum / static_cast<float>(numberOfPaths);
}

int main(int argc, char* argv[]) {
    // Simulation parameters
    int numberOfPaths = (argc > 1) ? std::stoi(argv[1]) : 1000000;
    int pathLength    = (argc > 2) ? std::stoi(argv[2]) : 10;
    int warmupRuns    = (argc > 3) ? std::stoi(argv[3]) : 2;
    int measureRuns   = (argc > 4) ? std::stoi(argv[4]) : 5;

    // Simulation const values
    const float S0 =     (argc > 5) ? std::stof(argv[5]) : 0.8f;
    const float sigma =  (argc > 6) ? std::stof(argv[6]) : 0.2f;
    const float dt     = (argc > 7) ? std::stof(argv[7]) : 1.0f;
    const float strike = (argc > 8) ? std::stof(argv[8]) : 1.5f;
    const float r      = (argc > 9) ? std::stof(argv[9]) : 0.0f;

    std::mt19937 gen(1234);
    volatile float sink = 0.0f;

    // --- 1. CPU warmup ---
    for (int w = 0; w < warmupRuns; w++) {
        sink = optionPriceEuropianCPU(numberOfPaths, pathLength, S0, sigma, dt, strike, gen, r);
    }

    // --- 2. CPU measurement (measureRuns average) ---
    double totalCpuMs = 0.0;
    float cpuPrice = 0.0f;
    for (int m = 0; m < measureRuns; m++) {
        auto start = std::chrono::high_resolution_clock::now();
        cpuPrice = optionPriceEuropianCPU(numberOfPaths, pathLength, S0, sigma, dt, strike, gen, r);
        auto end = std::chrono::high_resolution_clock::now();
        totalCpuMs += std::chrono::duration<double, std::milli>(end - start).count();
    }
    double avgCpuMs = totalCpuMs / measureRuns;

    // --- 3. GPU warmup ---
    for (int w = 0; w < warmupRuns; w++) {
        sink = optionPriceEuropeanCUDA(numberOfPaths, pathLength, S0, sigma, dt, strike, 100ULL + w, r);
    }

    // --- 4. GPU measurement---
    double totalGpuMs = 0.0;
    float gpuPrice = 0.0f;
    for (int m = 0; m < measureRuns; m++) {
        auto start = std::chrono::high_resolution_clock::now();
        gpuPrice = optionPriceEuropeanCUDA(numberOfPaths, pathLength, S0, sigma, dt, strike, 1000ULL + m, r);
        auto end = std::chrono::high_resolution_clock::now();
        totalGpuMs += std::chrono::duration<double, std::milli>(end - start).count();
    }
    double avgGpuMs = totalGpuMs / measureRuns;

    // CSV output
    std::cout << numberOfPaths << ";"
              << avgCpuMs << ";"
              << avgGpuMs << ";"
              << cpuPrice << ";"
              << gpuPrice << std::endl;

    return 0;
}