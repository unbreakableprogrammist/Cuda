#include "common.h"
#include <cfloat>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/functional.h>
#include <thrust/transform_reduce.h>
#include <thrust/count.h>
#include <thrust/inner_product.h>
#include <thrust/copy.h>

__constant__ double c_centroids[MAX_K * MAX_D];

struct AssignPointFunctor {
    // c++ automatycznie generuje konstruktor, który przyjmuje wszystkie pola struktury jako argumenty i przypisuje je do pól struktury
    const double* points;
    int* labels;
    int N, d, k;

    // device oznacza, że funkcja będzie wykonywana na GPU, a nie na CPU
    // int oznacza ze zwracamy int, czyli liczbe zmian, czyli jesli ktos zmienił klasę to zwracamy 1, jesli nie to 0
    // operator() - przeciazenie operatora (), czyli funkcja, która będzie wywoływana dla każdego punktu, czyli dla każdego i z counting_iterator
    __device__ int operator()(int i) const {
        // algorytm ten co zawsze 
        double minDist = DBL_MAX;
        int bestCluster = -1;
        for (int c = 0; c < k; ++c) {
            double dist = 0.0;
            for (int dim = 0; dim < d; ++dim) {
                double diff = points[static_cast<size_t>(dim) * N + i] - c_centroids[c * d + dim];
                dist += diff * diff;
            }
            if (dist < minDist) {
                minDist = dist;
                bestCluster = c;
            }
        }

        if (bestCluster != labels[i]) {
            labels[i] = bestCluster;
            return 1;
        }
        return 0;
    }
};

struct MaskedCoordFunctor {
    int targetCluster;

    __host__ __device__ double operator()(int label, double coord) const {
        return (label == targetCluster) ? coord : 0.0;
    }
};

void runGPU2(KMeansData& ds) {
    int N = ds.N;
    int d = ds.d;
    int k = ds.k;

    thrust::device_vector<double> d_points = ds.points;
    thrust::device_vector<int> d_labels = ds.labels;

    const double* points = thrust::raw_pointer_cast(d_points.data());
    int* labels = thrust::raw_pointer_cast(d_labels.data());

    for (int iter = 0; iter < 100; ++iter) {
        cudaMemcpyToSymbol(c_centroids, ds.centroids.data(), k * d * sizeof(double));

        int changes = thrust::transform_reduce( // transform_reduce to taka ala petla for
            thrust::device,
            thrust::make_counting_iterator(0), // start iterator
            thrust::make_counting_iterator(N), // koniec iterator
            AssignPointFunctor{points, labels, N, d, k}, // odpalamy nasza strukture, ona bedzie zwracac jeden jesli powiedzie sie jakas zmiana 
            0, // w przeciwnym wypadku zwracamy 0, czyli nie ma zmiany
            thrust::plus<int>{} // sumujemy wszystkie zmiany, czyli jesli ktos zmienił klasę to zwracamy 1, jesli nie to 0, a potem sumujemy wszystkie zmiany i zwracamy liczbe zmian
        );

        if (changes == 0) break;

        for (int c = 0; c < k; ++c) {
            int count = thrust::count(d_labels.begin(), d_labels.end(), c);
            if (count == 0) continue;

            for (int dim = 0; dim < d; ++dim) {
                auto dim_begin = d_points.begin() + static_cast<size_t>(dim) * N;
                double sum = thrust::inner_product(
                    d_labels.begin(),
                    d_labels.end(),
                    dim_begin,
                    0.0,
                    thrust::plus<double>{},
                    MaskedCoordFunctor{c}
                );
                ds.centroids[c * d + dim] = sum / count;
            }
        }
    }

    thrust::copy(d_labels.begin(), d_labels.end(), ds.labels.begin());
}