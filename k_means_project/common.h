#pragma once // robi tak ze te biblioteki zostana zaincludowane tylko raz w calym projekcie podczas kompilacji
#include <cstddef>
#include <string>
#include <vector>

constexpr int MAX_D = 20;
constexpr int MAX_K = 20;
constexpr int MAX_ITER = 100;

enum class DataFormat { txt, bin };
enum class Method { cpu, gpu1, gpu2 };

struct Config {
    DataFormat format;
    Method method;
    std::string input_file;
    std::string output_file;
};

struct KMeansData {
    int N = 0;
    int d = 0;
    int k = 0;

    // Płaska tablica SoA: współrzędna dim punktu idx leży pod data[dim * N + idx]
    std::vector<double> points;

    // Centroidy w układzie AoS: współrzędna xi klastra c leży pod centroids[c * d + xi]
    std::vector<double> centroids;

    // Przypisanie każdego punktu do klastra (0 .. k-1)
    std::vector<int> labels;
};

// Deklaracje funkcji z io.cpp
void printUsage(const char* prog_name);
bool parseArgs(int argc, char** argv, Config& cfg);
bool loadData(const Config& cfg, KMeansData& ds);
bool saveResults(const std::string& filename, const KMeansData& ds);
void runCPU(KMeansData& ds);
void runGPU1(KMeansData& ds);
void runGPU2(KMeansData& ds);