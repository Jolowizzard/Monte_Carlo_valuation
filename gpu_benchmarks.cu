#include <iostream>
#include <string>
#include <iomanip>
#include <random>
#include <chrono>
#include <cuda_runtime.h>
#include "kernels.h"

struct BenchResults{
    double avgTimeMs;
    float price;
};

template <typename Func>
BenchResults measurePerformance(int warmupRuns, int measureRuns, Func&& func){
    volatile float sink = 0.0f;

    for (int w = 0; w < warmupRuns; w++) {
        sink = func(100ULL + w);
    }

    double totalMs = 0.0;
    float lastPrice = 0.0f;
    for (int m = 0; m < measureRuns; m++) {
        auto start = std::chrono::high_resolution_clock::now();
        lastPrice = func(1000ULL + m);
        auto end = std::chrono::high_resolution_clock::now();

        totalMs += std::chrono::duration<double, std::milli>(end - start).count();
    }

    return { totalMs / measureRuns, lastPrice };
}

struct ThroughputResult {
    unsigned long long totalPaths;
    double elapsedSeconds;
    double pathsPerSecond;
    double finalPrice;
};

template <typename Func>
ThroughputResult measureMaxPathsInDuration(
    double targetSeconds,
    int batchPaths,
    Func&& func
) {
    // GPU warmup
    volatile float sink = func(100ULL);

    unsigned long long totalPaths = 0ULL;
    unsigned long long batchIndex = 0ULL;
    double weightedPriceSum = 0.0;

    auto start = std::chrono::high_resolution_clock::now();
    double elapsed = 0.0;

    while (true) {
        auto now = std::chrono::high_resolution_clock::now();
        elapsed = std::chrono::duration<double>(now - start).count();
        if (elapsed >= targetSeconds) {
            break;
        }

        float batchPrice = func(1000ULL + batchIndex);

        totalPaths += static_cast<unsigned long long>(batchPaths);
        weightedPriceSum += static_cast<double>(batchPrice);
        batchIndex++;
    }

    auto end = std::chrono::high_resolution_clock::now();
    double exactElapsed = std::chrono::duration<double>(end - start).count();

    double avgPrice = (batchIndex > 0) ? (weightedPriceSum / static_cast<double>(batchIndex)) : 0.0;
    double pps = static_cast<double>(totalPaths) / exactElapsed;

    return { totalPaths, exactElapsed, pps, avgPrice };
}

int main(int argc, char* argv[]) {

    // Simulation parameters
    int numberOfPaths = (argc > 2) ? std::stoi(argv[2]) : 1000000;
    int pathLength    = (argc > 3) ? std::stoi(argv[3]) : 10;
    int warmupRuns    = (argc > 4) ? std::stoi(argv[4]) : 2;
    int measureRuns   = (argc > 5) ? std::stoi(argv[5]) : 5;

    // Simulation const values
    const float S0 =     (argc > 6) ? std::stof(argv[6]) : 0.8f;
    const float sigma =  (argc > 7) ? std::stof(argv[7]) : 0.2f;
    const float dt     = (argc > 8) ? std::stof(argv[8]) : 1.0f;
    const float strike = (argc > 9) ? std::stof(argv[9]) : 1.5f;
    const float r      = (argc > 10) ? std::stof(argv[10]) : 0.0f;

    if (argc > 1 && std::string(argv[1]) == "--5min") {
        const double DURATION_SEC = 300.0;         
        const int BATCH_PATHS = 500000000;          

        std::vector<KernelVariant> fastVariants = {
            { "Philox",           optionPriceCUDA_Philox_SharedMem },
            { "Philox4",          optionPriceCUDA_Philox4_SharedMem },
            { "Grid-Stride-loop", optionPriceCUDA_GridStride },
        };

        std::cout << "Kernel;TotalPaths_5min;Elapsed_s;PathsPerSec;AvgPrice\n";
        for (const auto& variant : fastVariants) {
            auto res = measureMaxPathsInDuration(DURATION_SEC, BATCH_PATHS, [&](unsigned long long seed) {
                return variant.fn(BATCH_PATHS, pathLength, S0, sigma, dt, strike, seed, r);
            });

            std::cout << variant.name << ";"
                    << res.totalPaths << ";"
                    << std::fixed << std::setprecision(3) << res.elapsedSeconds << ";"
                    << std::setprecision(0) << res.pathsPerSecond << ";"
                    << std::setprecision(6) << res.finalPrice << "\n";
        }
        return 0;
    }


    std::vector<KernelVariant> gpuVariants = {
    { "Baseline", optionPriceCUDA_Baseline },
    { "Shared",   optionPriceCUDA_SharedMem },
    {"Philox", optionPriceCUDA_Philox_SharedMem},
    {"Philox4", optionPriceCUDA_Philox4_SharedMem},
    {"Grid-Stride-loop", optionPriceCUDA_GridStride},
    };


    for (const auto& variant : gpuVariants) {
        auto res = measurePerformance(warmupRuns, measureRuns, [&](unsigned long long seed) {
            return variant.fn(numberOfPaths, pathLength, S0, sigma, dt, strike, seed, r);
        });

        std::cout << ";" << res.avgTimeMs << ";" << res.price;
    }
    std::cout << std::endl;

    return 0;
}