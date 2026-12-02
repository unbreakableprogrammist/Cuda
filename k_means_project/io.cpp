// plik do wczytywania rzeczy 
#include "common.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

// funkcja ktora printuje gdy uzytkownik zle wywolal program
void printUsage(const char* prog_name) {
    printf("Poprawne wywolanie:\n");
    printf("  %s data_format computation_method input_file output_file\n\n", prog_name);
    printf("Parametry (wszystkie obowiazkowe, wielkosc liter ma znaczenie):\n");
    printf("  data_format        : txt | bin\n");
    printf("  computation_method : cpu | gpu1 | gpu2\n");
    printf("  input_file         : sciezka do pliku wejsciowego\n");
    printf("  output_file        : sciezka do pliku wynikowego\n");
}

// sparsuj wejscie i wypelnij strukture Config, zwraca true jesli wszystko ok, false jesli blad
bool parseArgs(int argc, char** argv, Config& cfg) {
    const char* prog_name = (argc > 0 && argv[0]) ? argv[0] : "KMeans";
    if (argc != 5) {
        fprintf(stderr, "Blad: niepoprawna liczba argumentow (podano %d, wymagane 4).\n\n", argc - 1);
        printUsage(prog_name);
        return false;
    }
    if (strcmp(argv[1], "txt") == 0) {
        cfg.format = DataFormat::txt;
    } else if (strcmp(argv[1], "bin") == 0) {
        cfg.format = DataFormat::bin;
    } else {
        fprintf(stderr, "Blad: niepoprawny data_format '%s' (dozwolone: txt, bin).\n\n", argv[1]);
        printUsage(prog_name);
        return false;
    }

    if (strcmp(argv[2], "cpu") == 0) {
        cfg.method = Method::cpu;
    } else if (strcmp(argv[2], "gpu1") == 0) {
        cfg.method = Method::gpu1;
    } else if (strcmp(argv[2], "gpu2") == 0) {
        cfg.method = Method::gpu2;
    } else {
        fprintf(stderr, "Blad: niepoprawna computation_method '%s' (dozwolone: cpu, gpu1, gpu2).\n\n", argv[2]);
        printUsage(prog_name);
        return false;
    }
    if (argv[3][0] == '\0' || argv[4][0] == '\0') {
        fprintf(stderr, "Blad: sciezki do plikow nie moga byc puste.\n\n");
        printUsage(prog_name);
        return false;
    }
    cfg.input_file = argv[3];
    cfg.output_file = argv[4];
    return true;
}


bool loadData(const Config& cfg, KMeansData& ds) {
    const bool is_bin = (cfg.format == DataFormat::bin); // true jesli binarny, false jesli txt
    // cfg.inpute_file to std::string, wiec trzeba zamienic na const char* przez c_str(), potem mamy is_bin ? "rb" : "r" - jesli binarny to 
    // read binary, jesli txt to read text, wszytsko do struktury FILE* f, ktora jest wskaźnikiem na plik, potem sprawdzamy czy f jest nullptr, 
    // jesli tak to blad i zwracamy false
    FILE* f = fopen(cfg.input_file.c_str(), is_bin ? "rb" : "r");
    if (!f) { 
        fprintf(stderr, "Blad: nie mozna otworzyc pliku wejsciowego '%s'.\n", cfg.input_file.c_str());
        return false;
    }
    // teraz wczytywanie jesli plik binarny 
    if (is_bin) {
        int header[3];
        if (fread(header, sizeof(int), 3, f) != 3) {
            fprintf(stderr, "Blad: nie udalo sie odczytac naglowka binarnego (12 bajtow).\n");
            fclose(f);
            return false;
        }
        // wpisujmey wczytane wartosci do struktury ds, czyli ds.N = header[0], ds.d = header[1], ds.k = header[2]
        ds.N = header[0];
        ds.d = header[1];
        ds.k = header[2];
    } else {
        if (fscanf(f, "%d %d %d", &ds.N, &ds.d, &ds.k) != 3) {
            fprintf(stderr, "Blad: nie udalo sie odczytac naglowka tekstowego (N d k).\n");
            fclose(f);
            return false;
        }
    }

    // Walidacja parametrow ze specyfikacji
    if (ds.N <= 0 || ds.d < 1 || ds.d > MAX_D || ds.k < 2 || ds.k > MAX_K || ds.k > ds.N) {
        fprintf(stderr, "Blad: niepoprawne wymiary danych w naglowku (N=%d, d=%d, k=%d).\n",
                ds.N, ds.d, ds.k);
        fclose(f);
        return false;
    }

    printf("  data format:          %s\n", is_bin ? "bin (binary)" : "txt (text)");
    printf("  data type:            double\n");
    printf("  number of points:     %d\n", ds.N);
    printf("  number of dimensions: %d\n", ds.d);
    printf("  number of clusters:   %d\n", ds.k);

    // castujemy ds.N do size_t, bo bedziemy go uzywac do alokacji wektorow, bo 50 000 000 punktow * 20 wymiarow = 1 000 000 000, 
    // a int moze miec max 2 147 483 647, wiec size_t jest bezpieczniejszy
    const size_t N = static_cast<size_t>(ds.N);
    const int d = ds.d;
    const int k = ds.k;

    // rozszerzamy wektory do odpowiednich rozmiarow, points to N * d, centroids to k * d, labels to N
    ds.points.resize(N * static_cast<size_t>(d));
    ds.centroids.resize(static_cast<size_t>(k) * static_cast<size_t>(d));
    ds.labels.assign(N, 0); // Wyzerowane etykiety (zgodne z logiem referencyjnym)

    // Wczytanie punktow z transpozycja AoS -> SoA w locie
    if (is_bin) {
        constexpr size_t CHUNK_POINTS = 65536; // bedziemy czytac takie kawalki po 2^16 punktow (wtedy 10 MB)
        // i zapisywac je do bufora a potem z bufor kawaleczkami do naszej struktury 
        std::vector<double> buf(CHUNK_POINTS * static_cast<size_t>(d));

        for (size_t offset = 0; offset < N; offset += CHUNK_POINTS) {
            const size_t count = std::min(CHUNK_POINTS, N - offset); // albo czytamy CHUNK_POINTS albo reszte jesli zostalo mniej niz CHUNK_POINTS
            const size_t elems_to_read = count * static_cast<size_t>(d); // czytamy count punktow * d wymiarow = count * d elementow

            if (fread(buf.data(), sizeof(double), elems_to_read, f) != elems_to_read) {
                fprintf(stderr, "Blad: nieoczekiwany koniec pliku binarnego przy punkcie %zu.\n", offset);
                fclose(f);
                return false;
            }
            // Przepisanie porcji z AoS (buf) do płaskiego SoA (ds.points)
            for (size_t p = 0; p < count; ++p) {
                for (int dim = 0; dim < d; ++dim) {
                    // teraz troche 'rozrzucamy' wspolrzedne, tak ze najpierw jest x wszystkich punktach, potem y w wszystkich punktach itd,
                    ds.points[static_cast<size_t>(dim) * N + (offset + p)] = buf[p * static_cast<size_t>(d) + static_cast<size_t>(dim)];
                }
            }
        }
    } else {
        for (size_t i = 0; i < N; ++i) { // dla kazdego punktu
            for (int dim = 0; dim < d; ++dim) { // dla kazdego wymiaru punktu
                if (fscanf(f, "%lf", &ds.points[static_cast<size_t>(dim) * N + i]) != 1) { // wczytujemy jedna wspolrzedna i wstawiamy ja odpowiednio 
                    fprintf(stderr, "Blad: nie udalo sie odczytac wspolrzednej dla punktu %zu.\n", i);
                    fclose(f);
                    return false;
                }
            }
        }
    }

    fclose(f);

    // inicjalizacja centroidow pierwszymi k punktami
    for (int c = 0; c < k; ++c) {
        for (int dim = 0; dim < d; ++dim) {
            ds.centroids[static_cast<size_t>(c) * d + dim] = ds.points[static_cast<size_t>(dim) * N + static_cast<size_t>(c)];
        }
    }
    return true;
}

bool saveResults(const std::string& filename, const KMeansData& ds) {
    FILE* f = fopen(filename.c_str(), "w");
    if (!f) {
        fprintf(stderr, "Blad: nie mozna otworzyc pliku wynikowego '%s' do zapisu.\n", filename.c_str());
        return false;
    }

    // zwiekszamy bufor fprintfa z 4kb do 1mb wiec bedzie mniej razy zapisywal
    setvbuf(f, nullptr, _IOFBF, 1 << 20);

    // Pierwsze k linii: wspolrzedne finalnych centroidow (z kropka i spacjami)
    for (int c = 0; c < ds.k; ++c) {
        for (int dim = 0; dim < ds.d; ++dim) {
            fprintf(f, "%10.4f%c",ds.centroids[static_cast<size_t>(c) * ds.d + dim],(dim + 1 == ds.d) ? '\n' : ' ');
        }
    }

    // Kolejne N linii: numer klastra dla kazdego punktu
    for (int i = 0; i < ds.N; ++i) {
        fprintf(f, "%3d\n", ds.labels[static_cast<size_t>(i)]);
    }

    fclose(f);
    return true;
}

