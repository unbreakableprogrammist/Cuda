#include "common.h"
#include <chrono>
#include <cstdio>
#include <limits>
using namespace std;

void runCPU(KMeansData& ds) {
    printf("Computing on CPU (cpu) ...\n");
    fflush(stdout);
    auto t_comp_start = std::chrono::steady_clock::now();

    // teraz wlasciwy algorytm k means 
    int ile_zmian = 0;
    // ten wektor bedzie dwu wymiarowy - dla kazdego punktu dla kazdej wspolrzednej bedziemy mieli sume wspolrzednych punktow mu przypisanych
    vector<vector<double>> suma(ds.k, vector<double>(ds.d, 0.0));
    vector<int> ile(ds.k, 0); // ile punktow przypisanych do kazdego centroidu
    for (int iter = 0; iter < 100; ++iter) {
        ile_zmian = 0;
        for (int i = 0; i < ds.N; ++i) { // idziemy po wszystkich punktach
            int closest_centroid = -1;
            double closest_distance = numeric_limits<double>::max(); // na poczatku ustawiamy najblizsza odleglosc na maksymalna wartosc double
            for (int c = 0; c < ds.k; ++c) { // idziemy po wszystkich centroidach
                double distance = 0.0; // odleglosc punktu i od centroidu c
                for (int dim = 0; dim < ds.d; ++dim) { // idziemy po wszystkich wymiarach punktu
                    double diff = ds.points[static_cast<size_t>(dim) * ds.N + static_cast<size_t>(i)] - ds.centroids[static_cast<size_t>(c) * ds.d + static_cast<size_t>(dim)]; // obliczamy roznice wspolrzednych punktu i i centroidu c w wymiarze dim
                    distance += diff * diff; // dodajemy kwadrat roznicy do odleglosci
                }
                if (distance < closest_distance) { // jesli odleglosc jest mniejsza niz najblizsza odleglosc to aktualizujemy najblizszy centroid i najblizsza odleglosc
                    closest_distance = distance;
                    closest_centroid = c;
                }
            }
            if (ds.labels[static_cast<size_t>(i)] != closest_centroid) {
                ile_zmian++;
                ds.labels[static_cast<size_t>(i)] = closest_centroid;
            }
            ile[closest_centroid]++;
            for (int dim = 0; dim < ds.d; ++dim) {
                suma[closest_centroid][dim] += ds.points[static_cast<size_t>(dim) * ds.N + static_cast<size_t>(i)];
            }
        }
        // teraz aktualizujemy centroidy
        for (int c = 0; c < ds.k; ++c) {
            if (ile[c] > 0) { // jezeli centroid dostal jakis punkt to
                for (int dim = 0; dim < ds.d; ++dim) {
                    ds.centroids[static_cast<size_t>(c) * ds.d + static_cast<size_t>(dim)] = static_cast<double>(suma[c][dim] / ile[c]); // w kazdym 
                }
            }
        }           
        // zerujemy sume i ile dla nastepnej iteracji
        for (int c = 0; c < ds.k; ++c) {
            ile[c] = 0;
            for (int dim = 0; dim < ds.d; ++dim) {
                suma[c][dim] = 0.0;
            }
        }
        printf("  iteration: %3d,  changes: %8d\n", iter, ile_zmian);
        fflush(stdout);
        if (ile_zmian == 0) {
            break; // jesli nie bylo zmian to konczymy iteracje
        }       
    }

    auto t_comp_end = std::chrono::steady_clock::now();
    printf("Computation completed, time: %.3f s\n\n",
           std::chrono::duration<double>(t_comp_end - t_comp_start).count());
}

