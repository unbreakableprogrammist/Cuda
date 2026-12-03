#!/usr/bin/env bash
set -euo pipefail

BIN="./KMeans"
GEN="/tmp/kmeans_gen_20d"
DATA="/tmp/kmeans_test_2mln_20d_20k.dat"
OUT1="/tmp/kmeans_out_20d_gpu1.txt"
OUT2="/tmp/kmeans_out_20d_gpu2.txt"

cleanup() {
    rm -f "$GEN" "$DATA" "$OUT1" "$OUT2"
}
trap cleanup EXIT

if [[ ! -x "$BIN" ]]; then
    echo "Blad: brak pliku wykonywalnego $BIN. Uruchom najpierw: make -j4"
    exit 1
fi

g++ -O3 -x c++ - -o "$GEN" << 'EOF'
#include <cstdio>
#include <random>
#include <vector>
int main() {
    int N = 2000000, d = 20, k = 20;
    FILE* f = fopen("/tmp/kmeans_test_2mln_20d_20k.dat", "wb");
    if (!f) { perror("fopen"); return 1; }
    fwrite(&N, sizeof(int), 1, f);
    fwrite(&d, sizeof(int), 1, f);
    fwrite(&k, sizeof(int), 1, f);
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(-100.0, 100.0);
    std::vector<double> buf(100000 * d);
    for (int i = 0; i < N; i += 100000) {
        for (double& x : buf) x = dist(gen);
        fwrite(buf.data(), sizeof(double), buf.size(), f);
    }
    fclose(f);
    return 0;
}
EOF

"$GEN"

echo "================ 2M/20D/20K: gpu1 ================"
"$BIN" bin gpu1 "$DATA" "$OUT1"

echo "================ 2M/20D/20K: gpu2 ================"
"$BIN" bin gpu2 "$DATA" "$OUT2"

diff -w -q "$OUT1" "$OUT2"
echo "DIFF 2M/20D/20K (gpu1 vs gpu2): OK"
