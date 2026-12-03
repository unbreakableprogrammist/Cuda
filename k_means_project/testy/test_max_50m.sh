#!/usr/bin/env bash
set -euo pipefail

BIN="./KMeans"
GEN="/tmp/kmeans_gen_50m"
DATA="/tmp/kmeans_test_50mln_20d_20k.dat"
OUT1="/tmp/kmeans_out_50m_gpu1.txt"
OUT2="/tmp/kmeans_out_50m_gpu2.txt"

cleanup() {
    rm -f "$GEN" "$DATA" "$OUT1" "$OUT2"
}
trap cleanup EXIT

if [[ ! -x "$BIN" ]]; then
    echo "Blad: brak pliku wykonywalnego $BIN. Uruchom najpierw: make -j4"
    exit 1
fi

AVAIL_GB=$(df -BG /tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [[ "$AVAIL_GB" -lt 10 ]]; then
    echo "Blad: za malo miejsca w /tmp (dostepne ${AVAIL_GB}G, wymagane >= 10G)."
    exit 1
fi

g++ -O3 -x c++ - -o "$GEN" << 'EOF'
#include <cstdio>
#include <cstdint>
#include <vector>

int main() {
    int N = 50000000, d = 20, k = 20;
    FILE* f = fopen("/tmp/kmeans_test_50mln_20d_20k.dat", "wb");
    if (!f) { perror("fopen"); return 1; }
    fwrite(&N, sizeof(int), 1, f);
    fwrite(&d, sizeof(int), 1, f);
    fwrite(&k, sizeof(int), 1, f);

    uint64_t s = 987654321ULL;
    auto rnd = [&]() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return static_cast<double>(s & 0xFFFF) / 65535.0 - 0.5;
    };

    const int CHUNK = 100000;
    std::vector<double> buf(static_cast<size_t>(CHUNK) * d);
    for (int base = 0; base < N; base += CHUNK) {
        for (int i = 0; i < CHUNK; ++i) {
            int idx = base + i;
            int cl = idx % k;
            double cx = static_cast<double>(cl % 5) * 12.0;
            double cy = static_cast<double>(cl / 5) * 12.0;
            buf[static_cast<size_t>(i) * d + 0] = cx + rnd() * 14.0;
            buf[static_cast<size_t>(i) * d + 1] = cy + rnd() * 14.0;
            for (int dim = 2; dim < d; ++dim) {
                buf[static_cast<size_t>(i) * d + dim] = rnd() * 6.0;
            }
        }
        fwrite(buf.data(), sizeof(double), buf.size(), f);
    }
    fclose(f);
    printf("Wygenerowano %s (8 GB)\n", "/tmp/kmeans_test_50mln_20d_20k.dat");
    return 0;
}
EOF

"$GEN"

echo "================ MAX 50M/20D/20K: gpu1 ================"
"$BIN" bin gpu1 "$DATA" "$OUT1"

echo "================ MAX 50M/20D/20K: gpu2 ================"
"$BIN" bin gpu2 "$DATA" "$OUT2"

diff -w -q "$OUT1" "$OUT2"
echo "DIFF 50M/20D/20K (gpu1 vs gpu2): OK"
