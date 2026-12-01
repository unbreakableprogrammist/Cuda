#include "common.h"

#include <cuda_runtime.h>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int MAX_K = 20;
constexpr int MAX_D = 20;

// Tablica w pamieci stalej karty (widoczna dla kernela, zapisywalna tylko z CPU)
__constant__ double c_centroids[MAX_K * MAX_D];

// Makro sprawdzajace bledy CUDA
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "Blad CUDA w %s:%d -> %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err));             \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

void runGPU1(KMeansData& ds){
    int N = ds.N;
    int d = ds.d;
    int k = ds.k;

    // zaalokowanie pamieci na karcie dla danych i wynikow

    // 1 przeliczenie na bajty ile potrzeba miejsca 
    size_t pointsBytes = static_cast<size_t>(N) * d * sizeof(double);
    size_t labelsBytes = static_cast<size_t>(N) * sizeof(int);
    size_t sumsBytes   = static_cast<size_t>(k) * d * sizeof(double);
    size_t countsBytes = static_cast<size_t>(k) * sizeof(int);
    
    // stworzenie wskaznikow na dane w pamieci karty
    double* d_points  = nullptr;
    int*    d_labels  = nullptr;
    double* d_sums    = nullptr;
    int*    d_counts  = nullptr;
    int*    d_changes = nullptr;
    
    // allokujemy dane na karcie - do d_points CPU dostaje wskaznik na zaalokowane miejsce na VRAM 
    CUDA_CHECK(cudaMalloc(&d_points, pointsBytes));
    CUDA_CHECK(cudaMalloc(&d_labels, labelsBytes));
    CUDA_CHECK(cudaMalloc(&d_sums, sumsBytes));
    CUDA_CHECK(cudaMalloc(&d_counts, countsBytes));
    CUDA_CHECK(cudaMalloc(&d_changes, sizeof(int)));

    // przekopiowanie naszej tabeli points i labels (przypisanie wstepne do centroidow) z CPU do VRAM
    CUDA_CHECK(cudaMemcpy(d_points, ds.points.data(), pointsBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_labels, ds.labels.data(), labelsBytes, cudaMemcpyHostToDevice));

    int blockSize = 256; // 8 warpow po 32 watki
    

}