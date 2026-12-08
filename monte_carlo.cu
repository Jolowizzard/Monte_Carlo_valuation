#include <iostream>
#include <cmath>
#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <random>
#include <cmath>

// Macro for erro detection
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "Blad CUDA w " << __FILE__ << ":" << __LINE__ \
                      << " - " << cudaGetErrorString(err) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

float normalCDF(float x) {
    return 0.5f * std::erfc(-x / std::sqrt(2.0f));
}

float calculateBlackScholesPrice(float S0, float K, float sigma, float T, float r = 0.0f) {
    float d1 = (std::log(S0 / K) + (r + 0.5f * sigma * sigma) * T) / (sigma * std::sqrt(T));
    float d2 = d1 - sigma * std::sqrt(T);
    return S0 * normalCDF(d1) - K * normalCDF(d2);
}

// GPU Kernel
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
        float brownMovementForStep = curand_normal(&state) * stepStdDev;
        interestRate += brownMovementForStep;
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
    float r = 0.0f
) {
    float* d_sum = nullptr;
    float h_sum = 0.0f;

    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));

    int threadsPerBlock = 256;
    int blocksPerGrid = (numberOfPaths + threadsPerBlock - 1) / threadsPerBlock;

    unsigned long long seed = 1234ULL;

    monteCarloEuropeanKernel<<<blocksPerGrid, threadsPerBlock>>>(
        numberOfPaths,
        pathLength,
        initialActionPrice,
        standardDeviation,
        timeInterval,
        strike,
        r,
        seed,
        d_sum
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_sum));

    return h_sum / static_cast<float>(numberOfPaths);
}

// timeInterval 1.0 equals to one day
float optionPriceEuropianCPU (const int numberOfPaths, const int pathLength, const float initialActionPrice, const float standardDeviation, const float timeInterval, const float strike, std::mt19937 & gen, float r = 0){
    float currentMoment = timeInterval * pathLength;
    float sum = 0.0f;

    std::normal_distribution<float> dist (0.0, standardDeviation * std::sqrt(timeInterval));
    for(int i = 0; i < numberOfPaths; i++){
        float interestRate = 0;
        for(int k = 0; k < pathLength; k++){
            float brownMovementForStep = dist(gen);
            interestRate += brownMovementForStep;
        }
        float actionPrice = initialActionPrice * std::exp(interestRate - ( (r + ((std::pow(standardDeviation,2) )/2)) * currentMoment));
        sum += std::max(actionPrice - strike, 0.0f);
    }
    return sum/float(numberOfPaths);
}

int main() {
    //setting up a generator with random seed, but can be changed for testing purposes
    std::random_device rd;
    std::mt19937 gen(rd());

    const int numberOfPaths = 1000000;
    const int pathLength = 20;
    const float initialActionPrice = 0.8f;
    const float standardDeviation = 0.2f;
    const float timeInterval = 1.0f; // Jeden dzień
    const float strike = 1.5f;

    float priceCPU = optionPriceEuropianCPU(numberOfPaths, pathLength, initialActionPrice, standardDeviation, timeInterval, strike, gen);

    float priceCUDA = optionPriceEuropeanCUDA(
        numberOfPaths, pathLength, initialActionPrice, standardDeviation, timeInterval, strike
    );

    float blackScholesPrice = calculateBlackScholesPrice(
        initialActionPrice, strike, standardDeviation, pathLength
    );

    std::cout << "Price of an european option (CPU), after " << timeInterval * (float)pathLength << " is : " << priceCPU << std::endl;
    std::cout << "Price of an european option (CUDA), after " << timeInterval * (float)pathLength << " is : " << priceCUDA << std::endl;
    std::cout << "Price of an european option calculated from Black-Scholes equation : " << blackScholesPrice << std::endl;
    std::cout << "Difference between prices (CPU) : " << std::abs(blackScholesPrice - priceCPU) << std::endl;
    std::cout << "Difference between prices (GPU) : " << std::abs(blackScholesPrice - priceCUDA) << std::endl;

    return 0;
}