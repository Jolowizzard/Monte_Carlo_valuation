#include <iostream>
#include <math.h>
#include <random>
#include <cmath>

#include <numbers>

float normalCDF(float x){
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

float calculateBlackSholesPrice (float S0, float K, float sigma, float T, float r = 0){
    float d1 = (std::log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * std::sqrt(T));
    float d2 = d1 - sigma * std::sqrt(T);
    return S0 * normalCDF(d1) - K * normalCDF(d2);
}

// timeInterval 1.0 equals to one day
float optionPriceEuropian (const int numberOfPaths, const int pathLength, const float initialActionPrice, const float standardDeviation, const float timeInterval, const float strike, std::mt19937 & gen, float r = 0){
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

int main (){
    //setting up a generator with random seed, but can be changed for testing purposes
    std::random_device rd;
    std::mt19937 gen(rd());

    const int numberOfPaths = 1000000;
    const int pathLength = 10;
    const float initialActionPrice = 0.8;
    const float standardDeviation = 0.2;
    const float timeInterval = 1.0; // One day
    const float strike = 1.5;

    float price = optionPriceEuropian(numberOfPaths, pathLength, initialActionPrice, standardDeviation, timeInterval, strike, gen);

    float blackSholesPrice = calculateBlackSholesPrice(initialActionPrice, strike, standardDeviation, pathLength);

    std::cout << "Price of an europian option, after " << timeInterval * (float)pathLength << " is : "<< price << std::endl;
    std::cout << "Price of an europian option calulated from Black-Sholes equation : " << blackSholesPrice << std::endl; 

    std::cout << "Difference, between prices : " << std::abs(blackSholesPrice - price) << std::endl;

    return 0;
}