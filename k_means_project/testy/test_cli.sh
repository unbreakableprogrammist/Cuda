#!/usr/bin/env bash
set -u

BIN="./KMeans"

if [[ ! -x "$BIN" ]]; then
    echo "Blad: brak pliku wykonywalnego $BIN. Uruchom najpierw: make -j4"
    exit 1
fi

check_fail() {
    local desc="$1"
    shift
    echo "--- Test CLI: $desc ---"
    "$@"
    local code=$?
    if [[ $code -eq 0 ]]; then
        echo "BLAD: oczekiwano kodu wyjscia != 0, otrzymano 0"
        exit 1
    fi
    echo "OK (exit=$code)"
}

check_fail "brak argumentow" "$BIN"
check_fail "wielkosc liter (GPU1)" "$BIN" bin GPU1 dane/points_5mln_4d_5c.dat /tmp/kmeans_err.txt
check_fail "niepoprawny format (csv)" "$BIN" csv gpu1 dane/points_5mln_4d_5c.dat /tmp/kmeans_err.txt
check_fail "nieistniejacy plik" "$BIN" bin gpu1 nie_ma_takiego_pliku.dat /tmp/kmeans_err.txt

rm -f /tmp/kmeans_err.txt
echo "Wszystkie testy CLI zakonczone pomyslnie."
