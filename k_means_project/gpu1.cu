#include "common.h"

#include <cuda_runtime.h>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;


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



template <int D>
__global__ void kmeansKernel(const double* __restrict__ points, int* __restrict__ labels,
    double* __restrict__ g_sums, int* __restrict__ g_counts, int* __restrict__ g_changes, int N, int k){
        
        // pamiec wpoldzielona dla wszystkich watkow w bloku
        __shared__ double s_sums[MAX_K * MAX_D];
        __shared__ int s_counts[MAX_K];
        __shared__ int s_changes;

        // zerowanie pamieci wspoldzielonej przed praca
        for (int j = threadIdx.x; j < k * D; j += blockDim.x) {
            s_sums[j] = 0.0;
        }
        if (threadIdx.x < k) {
            s_counts[threadIdx.x] = 0;
        }
        if (threadIdx.x == 0) {
            s_changes = 0;
        }
        __syncthreads();

        // blockIdx.x - indeks bloku w siatce
        // blockDim.x - liczba watkow w bloku 
        // threadIdx.x - indeks watku w bloku
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // globalny indeks watku
        int stride = blockDim.x * gridDim.x;             // liczba watkow na calej karcie (gridDim.x - liczba blokow razy ile watkow w bloku)
        int local_changes = 0;                           // prywatny licznik zmian watku

        // petla skacze i bierze nowa pule punktow 
        for (int i = idx; i < N; i += stride) {
            double pt[D];
            #pragma unroll
            for (int dim = 0; dim < D; ++dim) {
                pt[dim] = points[static_cast<size_t>(dim) * N + static_cast<size_t>(i)];
            }

            double minDist = DBL_MAX; // minimalna odleglosc do najblizszego centroidu
            int bestCluster = 0;      // indeks najblizszego centroidu
            for (int c = 0; c < k; ++c) {
                double dist = 0.0;
                #pragma unroll
                for (int dim = 0; dim < D; ++dim) {
                    double diff = pt[dim] - c_centroids[static_cast<size_t>(c) * D + dim];
                    dist += diff * diff;
                }
                if (dist < minDist) {
                    minDist = dist;
                    bestCluster = c;
                }
            }

            // zapisanie najlepszego centroidu dla tego punktu
            if (bestCluster != labels[static_cast<size_t>(i)]) {
                local_changes += 1;
                labels[static_cast<size_t>(i)] = bestCluster;
            }

            // dodanie punktu do lokalnych sum bloku
            atomicAdd(&s_counts[bestCluster], 1);
            #pragma unroll
            for (int dim = 0; dim < D; ++dim) {
                atomicAdd(&s_sums[static_cast<size_t>(bestCluster) * D + dim], pt[dim]);
            }
        }
        if (local_changes > 0) {
            atomicAdd(&s_changes, local_changes);
        }
        // synchronizujemy zeby wszystkie watki w bloku zakonczyly swoje obliczenia i zapisaly wyniki do pamieci wspoldzielonej
        __syncthreads();

        // zrzut wynikow bloku do pamieci globalnej 
        // j ty watek w bloku przerzuca j-ty element sumy do pamieci globalnej
        for (int j = threadIdx.x; j < k * D; j += blockDim.x) {
            if (s_sums[j] != 0.0) {
                atomicAdd(&g_sums[j], s_sums[j]);
            }
        }
        // teraz w s_counts jest maks 20 miejsc wiec po prostu jesli nasz watek ma indeks < k to dodaje licznik do pamieci globalnej 
        if (threadIdx.x < k && s_counts[threadIdx.x] > 0) {
            atomicAdd(&g_counts[threadIdx.x], s_counts[threadIdx.x]);
        }
        // i tylko zerowy watek dodaje licznik zmian do pamieci globalnej jesli byly jakies zmiany w tym bloku
        if (threadIdx.x == 0 && s_changes > 0) {
            atomicAdd(g_changes, s_changes);
        }
}

template <int D>
struct KernelLauncher {
    static void run(int runtime_d, int numBlocks, int blockSize,
                    const double* d_points, int* d_labels,
                    double* d_sums, int* d_counts, int* d_changes,
                    int N, int k) {
        if (runtime_d == D) {
            kmeansKernel<D><<<numBlocks, blockSize>>>(
                d_points, d_labels, d_sums, d_counts, d_changes, N, k);
        } else {
            KernelLauncher<D - 1>::run(runtime_d, numBlocks, blockSize,
                d_points, d_labels, d_sums, d_counts, d_changes, N, k);
        }
    }
};

template <>
struct KernelLauncher<0> {
    static void run(int, int, int, const double*, int*, double*, int*, int*, int, int) {}
};

void runGPU1(KMeansData& ds){
    int N = ds.N;
    int d = ds.d;
    int k = ds.k;

    // zaalokowanie pamieci na karcie dla danych i wynikow

    // przeliczenie na bajty ile potrzeba miejsca 
    size_t pointsBytes = static_cast<size_t>(N) * d * sizeof(double); // ile bajtow zajmuje tablica punktow
    size_t labelsBytes = static_cast<size_t>(N) * sizeof(int); // ile bajtow zajmuje tablica etykiet
    size_t sumsBytes   = static_cast<size_t>(k) * d * sizeof(double); // ile bajtow zajmuje tablica centroidow / sum dla kazdej wspolrzednej centroidu
    size_t countsBytes = static_cast<size_t>(k) * sizeof(int); // ile bajtow zajmuje tablica licznikow dla kazdego centroidu
    
    // stworzenie wskaznikow na dane w pamieci karty
    double* d_points  = nullptr; // wskaznik na tablice punktow w pamieci VRAM
    int*    d_labels  = nullptr; // wskaznik na tablice etykiet w pamieci VRAM
    double* d_sums    = nullptr; // wskaznik na tablice sum dla kazdej wspolrzednej centroidu w pamieci VRAM
    int*    d_counts  = nullptr; // wskaznik na tablice licznikow dla kazdego centroidu w pamieci VRAM
    int*    d_changes = nullptr; // wskaznik na licznik ile zmian w pamieci VRAM
    
    // allokujemy dane na karcie - do d_points CPU dostaje wskaznik na zaalokowane miejsce na VRAM 
    printf("Copying data CPU -> GPU (gpu1) ...\n");
    fflush(stdout);
    auto t_h2d_start = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMalloc(&d_points, pointsBytes));
    CUDA_CHECK(cudaMalloc(&d_labels, labelsBytes));
    CUDA_CHECK(cudaMalloc(&d_sums, sumsBytes));
    CUDA_CHECK(cudaMalloc(&d_counts, countsBytes));
    CUDA_CHECK(cudaMalloc(&d_changes, sizeof(int)));

    // przekopiowanie naszej tabeli points i labels (przypisanie wstepne do centroidow) z CPU do VRAM
    CUDA_CHECK(cudaMemcpy(d_points, ds.points.data(), pointsBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_labels, ds.labels.data(), labelsBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    auto t_h2d_end = std::chrono::steady_clock::now();
    printf("Transfer CPU -> GPU completed, time: %.3f s\n\n",
           std::chrono::duration<double>(t_h2d_end - t_h2d_start).count());

    int blockSize = 256; // 8 warpow po 32 watki
    int numSMs = 0; // ile SM jest na karcie
    int maxThreadsPerSM = 0; // ile watkow jest na SM 
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&maxThreadsPerSM, cudaDevAttrMaxThreadsPerMultiProcessor, 0));

    // Dokladnie tyle blokow, zeby zapelnic 100% aktywnych watkow na calej karcie
    int numBlocks = (numSMs * maxThreadsPerSM) / blockSize;

    // Zabezpieczenie dla malych plikow testowych kiedy liczba punktow < liczba dostepnych watkow (nie tworzymy pustych blokow)
    int maxBlocks = (N + blockSize - 1) / blockSize;
    if (numBlocks > maxBlocks) numBlocks = maxBlocks; 

    // Male bufory po stronie CPU na wyniki z kazdej iteracji
    vector<double> c_sums(static_cast<size_t>(k) * d);
    vector<int> c_counts(static_cast<size_t>(k));
    int c_changes = 0;

    printf("Computing on GPU (gpu1) ...\n");
    fflush(stdout);
    auto t_comp_start = std::chrono::steady_clock::now();

    for (int iter = 0; iter < 100; ++iter){
        // wysylamy obecne centroidy do pamieci stalej karty (widocznej dla kernela)
        CUDA_CHECK(cudaMemcpyToSymbol(c_centroids, ds.centroids.data(), sumsBytes));
        
        // Zerujemy sumy, liczniki i zmiany tablic/ zmiennych znajdujacych sie w VRAM
        CUDA_CHECK(cudaMemset(d_sums, 0, sumsBytes));
        CUDA_CHECK(cudaMemset(d_counts, 0, countsBytes));
        CUDA_CHECK(cudaMemset(d_changes, 0, sizeof(int)));

        // Odpalamy funkcje na GPU: <<<liczba_blokow, watkow_w_bloku>>>
        KernelLauncher<MAX_D>::run(d, numBlocks, blockSize, d_points, d_labels, d_sums, d_counts, d_changes, N, k);
        CUDA_CHECK(cudaGetLastError()); // sprawdza, czy kernel w ogole wystartowal

        // Pobieramy wyniki z GPU na CPU (ta funkcja automatycznie czeka na koniec kernela)
        CUDA_CHECK(cudaMemcpy(c_sums.data(), d_sums, sumsBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c_counts.data(), d_counts, countsBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&c_changes, d_changes, sizeof(int), cudaMemcpyDeviceToHost));

        // Liczymy nowe srodki na CPU
        for (int c = 0; c < k; ++c) {
            if (c_counts[c] > 0) {
                for (int dim = 0; dim < d; ++dim) {
                    ds.centroids[static_cast<size_t>(c) * d + dim] = c_sums[static_cast<size_t>(c) * d + dim] / c_counts[c];
                }
            }
        }
        printf("  iteration: %3d,  changes: %8d\n", iter, c_changes);
        fflush(stdout);
        // konczymy iteracje, jesli nie bylo zmian w przypisaniu punktow do centroidow
        if (c_changes == 0) {
            break;
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t_comp_end = std::chrono::steady_clock::now();
    printf("Computation completed, time: %.3f s\n\n",
           std::chrono::duration<double>(t_comp_end - t_comp_start).count());

    // Sciagamy finalne przypisania punktow z GPU na CPU
    printf("Copying results GPU -> CPU (gpu1) ...\n");
    fflush(stdout);
    auto t_d2h_start = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemcpy(ds.labels.data(), d_labels, labelsBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t_d2h_end = std::chrono::steady_clock::now();
    printf("Transfer GPU -> CPU completed, time: %.3f s\n\n",
           std::chrono::duration<double>(t_d2h_end - t_d2h_start).count());

    // Zwalniamy pamiec VRAM 
    CUDA_CHECK(cudaFree(d_points));
    CUDA_CHECK(cudaFree(d_labels));
    CUDA_CHECK(cudaFree(d_sums));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_changes));

}
