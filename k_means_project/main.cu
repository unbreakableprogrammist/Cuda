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

    const char* method_name = (cfg.method == Method::cpu)  ? "cpu"
                            : (cfg.method == Method::gpu1) ? "gpu1"
                            : "gpu2";
    printf("Algorithm: %s\n\n", method_name);

    // Wczytywanie danych
    printf("Reading data to CPU ...\n");
    fflush(stdout);
    auto t0 = Clock::now();
    if (!loadData(cfg, ds)) {
        return 1;
    }
    auto t1 = Clock::now();
    printf("Data read, time: %.3f s\n\n", elapsedSeconds(t0, t1));

    //  Obliczenia
    switch (cfg.method) {
        case Method::cpu:
            runCPU(ds);
            break;
        case Method::gpu1:
            runGPU1(ds);
            break;
        case Method::gpu2:
            runGPU2(ds);
            break;
        default:
            fprintf(stderr, "Unknown method\n");
            return 1;
    }

    // Zapis wynikow
    printf("Saving results to file ...\n");
    fflush(stdout);
    auto t4 = Clock::now();
    if (!saveResults(cfg.output_file, ds)) {
        return 1;
    }
    auto t5 = Clock::now();
    printf("Results saved, time: %.3f s\n\n", elapsedSeconds(t4, t5));
    printf("Total execution time: %.3f s\n", elapsedSeconds(t0, t5));

    return 0;
}

