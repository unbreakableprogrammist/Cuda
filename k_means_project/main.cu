#include "common.h"

#include <chrono>
#include <cstdio>

using Clock = std::chrono::steady_clock;

static double elapsedSeconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

int main(int argc, char** argv) {
    Config cfg;
    if (!parseArgs(argc, argv, cfg)) {
        return 1;
    }

    KMeansData ds;

    // Wczytywanie danych
    auto t0 = Clock::now();
    if (!loadData(cfg, ds)) {
        return 1;
    }
    auto t1 = Clock::now();
    printf("Read time:    %.3f s\n", elapsedSeconds(t0, t1));

    //  Obliczenia
    auto t2 = Clock::now();
    switch (cfg.method) {
        case Method::cpu:
            runCPU(ds);
            break;
        case Method::gpu1:
            fprintf(stderr, "Blad: tryb gpu1 nie jest jeszcze zaimplementowany.\n");
            return 1;
        case Method::gpu2:
            fprintf(stderr, "Blad: tryb gpu2 nie jest jeszcze zaimplementowany.\n");
            return 1;
    }
    auto t3 = Clock::now();
    printf("Compute time: %.3f s\n", elapsedSeconds(t2, t3));

    // Zapis wynikow
    auto t4 = Clock::now();
    if (!saveResults(cfg.output_file, ds)) {
        return 1;
    }
    auto t5 = Clock::now();
    printf("Write time:   %.3f s\n", elapsedSeconds(t4, t5));
    printf("Total time:   %.3f s\n", elapsedSeconds(t0, t5));

    return 0;
}
