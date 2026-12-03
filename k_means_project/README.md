# Projekt 1.9: Równoległy algorytm klasteryzacji k-means (CUDA)

Dokumentacja wstępna (plan implementacji) oraz specyfikacja techniczna projektu realizowanego w ramach przedmiotu **Procesory graficzne w zastosowaniach obliczeniowych** (Wydział MiNI PW).

---

## 1. Cel projektu i założenia algorytmiczne

Celem projektu jest implementacja oraz porównanie wydajności równoległego algorytmu grupowania **k-means** w środowisku NVIDIA CUDA dla dużych zbiorów danych wielowymiarowych, wraz z sekwencyjną implementacją referencyjną na CPU.

### Parametry i reguły algorytmu
* **Skala danych:** liczba punktów $N \le 50\,000\,000$, liczba wymiarów $d \in [1, 20]$, liczba klastrów $k \in [2, 20]$.
* **Precyzja obliczeń:** liczby zmiennoprzecinkowe podwójnej precyzji (`double`, 8 bajtów).
* **Inicjalizacja centroidów:** obowiązkowy wybór **pierwszych $k$ punktów** ze zbioru wejściowego.
* **Przypisanie do klastra:** każdy punkt przypisywany jest do najbliższego centroidu według kwadratu odległości euklidesowej (bez kosztownego pierwiastkowania); w przypadku remisu wybierany jest klaster o mniejszym indeksie.
* **Warunek stopu:** brak zmiany przynależności do klastrów dla wszystkich $N$ punktów w bieżącej iteracji **lub** osiągnięcie limitu $100$ iteracji.
* **Obsługa pustych klastrów:** jeżeli do klastra $c$ nie trafi żaden punkt ($\text{count}[c] = 0$), centroid zachowuje swoją pozycję z poprzedniej iteracji (zabezpieczenie przed dzieleniem przez zero).

---

## 2. Model danych i optymalizacja pamięci

### Wczytywanie danych i transpozycja AoS $\rightarrow$ SoA
W obu formatach wejściowych (`txt` oraz `bin`) współrzędne pojedynczego punktu leżą w pliku obok siebie (układ AoS: $x_0, y_0, \dots, x_1, y_1, \dots$). Aby uniknąć duplikowania danych w pamięci RAM (przy $N = 50\text{ mln}$ i $d = 20$ zbiór zajmuje $8\text{ GB}$), transpozycja odbywa się **w locie podczas czytania pliku**:
* Dla formatu `txt` współrzędne czytane są funkcją `fscanf` i od razu zapisywane pod docelowym indeksem SoA.
* Dla formatu `bin` plik czytany jest funkcją `fread` porcjami (np. po 65 536 punktów = $2^{16}$) do niewielkiego bufora pomocniczego, z którego współrzędne od razu trafiają do tablicy SoA.

### Układ tablic i koalescencja odczytów na GPU
Wszystkie punkty przechowywane są w jednej płaskiej tablicy jednowymiarowej `data` (wymaga pojedynczego wywołania `cudaMalloc`), a rozmiary w bajtach obliczane są wyłącznie w 64-bitowym typie `size_t`:
* Współrzędna `dim` punktu `idx` znajduje się pod indeksem:
  $$\text{index} = \text{dim} \cdot N + \text{idx}$$
* Ponieważ w każdym kroku sąsiednie wątki w warpie ($\text{idx}, \text{idx}+1, \dots, \text{idx}+31$) przetwarzają sąsiednie punkty, czytają one w tym samym takcie sąsiadujące 8-bajtowe słowa `double` w VRAM, zapewniając pełną koalescencję transakcji pamięciowych.
* Pozostałe tablice w pamięci globalnej: `labels[N]` (aktualne przypisania punktów), `sums[k * d]` oraz `count[k]` (akumulatory do wyznaczania nowych środków klastrów).

### Wykorzystanie pamięci stałej (`__constant__`)
Przy maksymalnych parametrach zadania ($k = 20, d = 20$, typ `double`) tablica aktualnych centroidów zajmuje zaledwie **$20 \times 20 \times 8\text{ B} = 3200\text{ B}$** (ok. $3,1\text{ KB}$), więc mieści się z dużym zapasem w $64\text{ KB}$ pamięci stałej GPU.

Na początku każdej iteracji aktualne pozycje centroidów kopiowane są do `__constant__` (funkcją `cudaMemcpyToSymbol`) z dwóch powodów:
* **Sprzętowy broadcast w obrębie warpa:** Wszystkie wątki w warpie porównują swoje punkty z tymi samymi centroidami w dokładnie tej samej kolejności. Ponieważ w danym kroku wszystkie 32 wątki pytają o ten sam adres, Constant Cache pobiera wartość raz i rozsyła ją jednocześnie do całego warpa (*broadcast*) z opóźnieniem zbliżonym do odczytu z rejestrów.
* **Ochrona pamięci podręcznej L1/L2:** Przy $50\text{ mln}$ punktów strumień danych nieustannie przepływa przez pamięć podręczną L1/L2. Umieszczenie centroidów w `__constant__` daje im odizolowany tor pamięci podręcznej, którego miliony punktów nigdy nie nadpiszą.

---

## 3. Warianty obliczeniowe (`cpu`, `gpu1`, `gpu2`)

Program realizuje trzy tryby obliczeniowe wybierane parametrem linii poleceń (`computation_method`):

1. **`cpu` (Wersja sekwencyjna — referencyjna):**
   * Jednowątkowa implementacja algorytmu k-means w czystym C/C++ bez zewnętrznych bibliotek.
   * Służy do weryfikacji identyczności wyników z obiema metodami GPU oraz stanowi punkt odniesienia do wyznaczenia przyspieszenia (*speedup*) uzyskanego na GPU.

2. **`gpu1` (Czysta CUDA — ręczne kernele i redukcja blokowa w `__shared__`):**
   * Niskopoziomowa implementacja napisana bezpośrednio w CUDA C++, zaprojektowana tak, aby w jednym głównym przebiegu po 8-gigabajtowej tablicy punktów zarówno przypisać punkty do klastrów, jak i zebrać sumy pod nowe centroidy (bez dwukrotnego czytania danych z VRAM-u):
     * **Stała liczba bloków zamiast setek tysięcy małych bloków:** Zamiast tworzyć ok. 200 tysięcy bloków (po jednym na każde 256 punktów), uruchamiamy stałą, mniejszą siatkę (np. 1024 bloki po 256 wątków) — tak dobraną, aby w 100% zająć wszystkie jednostki obliczeniowe karty. Każdy wątek przetwarza swój punkt startowy, a następnie w pętli przeskakuje o łączną liczbę wszystkich wątków na karcie, aż przerobi cały zbiór. Dzięki temu karta nie traci czasu na ciągłe tworzenie i zamykanie tysięcy bloków, a każdy blok przemiela u siebie tysiące punktów i wysyła wynik do wolnej pamięci globalnej tylko raz na sam koniec.
     * **Wyznaczanie `best_c` z pamięci `__constant__` i zliczanie zmian:** W każdym kroku pętli wątek pobiera współrzędne swojego punktu koalescencyjnie z tablicy SoA i porównuje je ze wszystkimi $k$ centroidami leżącymi w pamięci `__constant__` (korzystając ze sprzętowego rozgłosu *broadcast* dla całego warpa). Liczy kwadrat odległości euklidesowej, wybiera najbliższy klaster `best_c` (przy remisie bierze mniejszy indeks) i zapisuje go do `labels[idx]`. Każdy wątek zlicza swoje zmiany przynależności lokalnie w prywatnej zmiennej (w rejestrze), a po zakończeniu pętli dopisuje je przez `atomicAdd` do jednego licznika bloku w pamięci współdzielonej (`__shared__ int s_changed`). Po barierze `__syncthreads()` tylko jeden wątek z bloku dodaje wynik bloku do globalnego licznika zmian.
     * **Wyliczanie nowych centroidów (średniej arytmetycznej) między blokami:** Pojedynczy blok widzi tylko wycinek całego zbioru, więc nie może od razu dzielić przez liczbę punktów. Zamiast tego każdy blok ma w swojej szybkiej pamięci współdzielonej lokalny „brudnopis”: `__shared__ double s_sums[20][21]` oraz liczniki `__shared__ int s_count[20]` (dodatkowa 21. kolumna to padding, który przesuwa adresy między bankami pamięci i eliminuje konflikty banków). Wątki dopisują współrzędne i podbijają liczniki lokalnie w `__shared__`, a dopiero po zakończeniu pętli i barierze `__syncthreads()` pierwsze $k$ wątków bloku dodaje te sumy częściowe przez `atomicAdd` do globalnych tablic `sums` i `count` w VRAM-ie. Na sam koniec lekki kernel finalizujący ($k \cdot d$ wątków) dzieli łączne sumy przez łączną liczbę punktów w każdym klastrze (zostawiając stary centroid, jeśli `count[c] == 0`) i kopiuje nowe współrzędne do `__constant__`.

3. **`gpu2` (Biblioteka NVIDIA Thrust — gotowe algorytmy równoległe bez sortowania):**
   * Wysokopoziomowa implementacja oparta na oficjalnej bibliotece **NVIDIA Thrust** (wbudowanej w CUDA), w której zamiast ręcznie zarządzać wątkami i pamięcią współdzieloną, korzystamy z gotowych operacji równoległych na całych tablicach:
     * **Przypisanie punktów i zliczenie zmian w jednym przejściu:** Zamiast tworzyć w pamięci tablicę z numerami punktów `0..N-1` (co zmarnowałoby dodatkowe setki megabajtów VRAM-u), używamy wirtualnego iteratora liczącego (`thrust::counting_iterator`), który generuje indeksy w locie. Wywołujemy na nim jedną operację `thrust::transform_reduce`: dla każdego punktu nasz funktor czyta współrzędne z tablicy SoA, porównuje je z centroidami w `__constant__`, wpisuje nowy numer klastra do `labels[idx]` i zwraca `1` (gdy klaster się zmienił) lub `0` (gdy został ten sam), a Thrust od razu w trakcie działania sumuje wszystkie zmiany.
     * **Wyliczenie nowych centroidów bez sortowania danych:** Zamiast sortować punkty według klastrów, zostawiamy wszystkie dane w ich pierwotnym, ciągłym układzie SoA i liczymy nowe średnie osobno dla każdego z $k$ klastrów. Najpierw za pomocą `thrust::count` sprawdzamy, ile punktów w tablicy `labels` ma przypisany dany klaster `c`. Następnie dla każdego wymiaru przechodzimy liniowo przez odpowiedni fragment tablicy `data` z prostym warunkiem (`thrust::inner_product`): jeśli punkt należy do klastra `c`, dodaj jego współrzędną do sumy; w przeciwnym razie dodaj zero. Na koniec dzielimy zebraną sumę przez liczbę punktów w klastrze (zostawiając stary centroid przy pustym klastrze) i kopiujemy nowe współrzędne do `__constant__`.
     * **Dlaczego rezygnujemy z sortowania:** Przy skali do $50\text{ mln}$ punktów i $d = 20$ główna tablica zajmuje ok. $8\text{ GB}$ pamięci. Klasyczne podejście z sortowaniem wymagałoby alokacji dodatkowych wielkich tablic na klucze, indeksy i pamięć roboczą (ryzyko błędu *Out Of Memory* na karcie), a po posortowaniu indeksów wątki musiałyby skakać po losowych miejscach w pamięci, tracąc koalescencję odczytów. Nasze podejście zużywa zero dodatkowej pamięci na kopie tablic i zawsze czyta dane po kolei.

### Optymalizacja w czasie kompilacji: metaprogramowanie szablonowe (`template <int D>`)

Ponieważ ze specyfikacji zadania wiemy, że liczba wymiarów $d$ zawsze mieści się w przedziale $[1, 20]$, możemy przenieść wiedzę o wymiarze z czasu wykonania programu (*runtime*) do czasu kompilacji (*compile-time*). Zamiast przekazywać `d` jako zwykłą zmienną do kernela, czynimy ją parametrem szablonu `template <int D>`, dzięki czemu kompilator generuje 20 wyspecjalizowanych wersji funkcji - osobno dla każdego wymiaru.

#### Dlaczego działa to szybciej na GPU?
* **Uniknięcie ucieczki danych z rejestrów (*Register Spilling*):** Sprzętowe rejestry procesora GPU nie mają adresów jak zwykła pamięć i nie potrafią być indeksowane dynamicznie zmienną w pętli (np. `punkt[dim]`). Gdy rozmiar lokalnej tablicy współrzędnych punktu zależy od zmiennej `d`, kompilator nie może umieścić jej w rejestrach i przenosi ją do pamieci lokalnej, która fizycznie leży w wolnym VRAM-ie. Dzięki stałej szablonu `D` oraz dyrektywie `#pragma unroll` kompilator całkowicie rozwija pętle po wymiarach, zamieniając dynamiczne indeksy na stałe (`punkt[0]`, `punkt[1]`, ...), co pozwala trzymać współrzędne w najszybszych rejestrach karty.
* **Eliminacja narzutu obsługi pętli:** Rozwinięcie pętli usuwa instrukcje inkrementacji licznika oraz sprawdzania warunku stopu przy każdym porównywaniu punktu z kolejnymi centroidami.

#### Rekurencja szablonów zamiast ręcznego bloku `switch`
Ponieważ dokładną wartość `d` poznajemy dopiero po wczytaniu nagłówka pliku wejściowego, do uruchomienia właściwej wersji kernela wykorzystujemy **rekurencję szablonów**. Kompilator sam generuje w czasie kompilacji łańcuch wywołań od `D = 20` w dół aż do specjalizacji bazowej dla `D = 0`, która zatrzymuje rekurencję:

```cpp
// Krok ogólny: obsłuż wymiar D albo przekaż niżej do D - 1
template <int D>
struct Launcher {
    static void run(int runtime_d, /* argumenty kernela */) {
        if (runtime_d == D) {
            mojKernel<D><<<bloki, watki>>>(/* argumenty */);
        } else {
            Launcher<D - 1>::run(runtime_d, /* argumenty */);
        }
    }
};

// Warunek stopu (specjalizacja dla D = 0): koniec odliczania
template <>
struct Launcher<0> {
    static void run(int, /* argumenty */) {} 
};
```

---

## 4. Interfejs programu i formaty danych

### Kompilacja
Projekt kompilowany jest bez ostrzeżeń za pomocą narzędzia `make`:
```bash
make
```

### Wywołanie programu
```bash
./KMeans data_format computation_method input_file output_file
```
* `data_format`: `txt` lub `bin`
* `computation_method`: `gpu1`, `gpu2` lub `cpu`
* `input_file`: ścieżka do pliku wejściowego
* `output_file`: ścieżka do pliku wynikowego

*(Wielkość liter ma znaczenie, a wszystkie parametry są obowiązkowe. W przypadku podania błędnej liczby lub niepoprawnej wartości argumentów program wypisuje instrukcję poprawnego wywołania i kończy działanie z kodem błędu).*

### Formaty plików
* **Wejście `txt`:** Pierwsza linia zawiera trzy liczby całkowite `N d k`. Kolejne $N$ linii zawiera po $d$ liczb zmiennoprzecinkowych (separator dziesiętny: kropka). Odczyt realizowany funkcją `fscanf`.
* **Wejście `bin`:** Nagłówek $12$ bajtów ($3 \times \text{int}$: `N`, `d`, `k`), a następnie $N \cdot d$ 8-bajtowych liczb typu `double` zapisanych punkt po punkcie. Odczyt realizowany funkcją `fread`.
* **Wyjście (zawsze `txt`):** Pierwsze $k$ linii zawiera współrzędne finalnych centroidów (po $d$ liczb typu `double` rozdzielonych spacjami, z kropką jako separatorem dziesiętnym), kolejne $N$ linii zawiera przypisany numer klastra (`0` do `k - 1`) dla każdego punktu. Zapis realizowany funkcją `fprintf`.

---

## 5. Kontrola błędów, pomiary wydajności i raportowanie

### Kontrola poprawności wykonania
* Każde wywołanie API CUDA (`cudaMalloc`, `cudaMemcpy`, `cudaMemcpyToSymbol`) oraz uruchomienie kernela (`cudaGetLastError()`) jest chronione makrem `CUDA_CHECK`, które w przypadku błędu wypisuje komunikat diagnostyczny, zwalnia zaalokowane zasoby i przerywa program.

### Raportowanie na `stdout` i pomiary czasu
Program wypisuje na standardowe wyjście (w czystym formacie tekstowym, z możliwością przekierowania do pliku):
* **Parametry uruchomienia:** informacje o wczytywanych danych (liczba punktów $N$, liczba wymiarów $d$, liczba klastrów $k$, format danych `txt`/`bin`) oraz wybrany algorytm obliczeniowy (`cpu`, `gpu1` lub `gpu2`).
* **Przebieg faz, postęp i czasy wykonania:** komunikaty o rozpoczęciu, postępie (w miarę możliwości) oraz zmierzonym czasie trwania każdej fazy programu:
  1. Wczytanie danych z dysku i transpozycja AoS $\rightarrow$ SoA
  2. Alokacja pamięci oraz transfer danych CPU $\rightarrow$ GPU
  3. Obliczenia właściwe (z wypisaniem w każdej iteracji jej numeru oraz liczby punktów, które zmieniły przypisanie do klastra)
  4. Transfer wyników GPU $\rightarrow$ CPU
  5. Zapis wyników do pliku tekstowego

---

## 6. Struktura projektu i opis plików źródłowych

```text
k_means_project/
├── common.h      # Stałe, struktury danych i deklaracje funkcji
├── main.cu       # Punkt wejścia programu i orkiestracja faz wykonania
├── io.cpp        # Walidacja CLI, wczytywanie danych (txt/bin) i zapis wyników
├── cpu.cpp       # Sekwencyjna implementacja referencyjna na CPU
├── gpu1.cu       # Równoległa implementacja CUDA (własny kernel + __shared__ + __constant__)
├── gpu2.cu       # Równoległa implementacja CUDA z wykorzystaniem biblioteki NVIDIA Thrust
├── Makefile      # Reguły kompilacji rozdzielonej na pliki obiektowe (.o)
├── dane/         # Przykładowe zbiory testowe (bin/txt), wyniki wzorcowe i log referencyjny
└── README.md     # Dokumentacja projektu
```

### Opis poszczególnych plików
* **`common.h`** — definiuje stałe ze specyfikacji (`MAX_D = 20`, `MAX_K = 20`, `MAX_ITER = 100`), typy wyliczeniowe `DataFormat` (`txt`, `bin`) oraz `Method` (`cpu`, `gpu1`, `gpu2`), struktury `Config` i `KMeansData` (płaski bufor SoA `points`, tablica `centroids`, wektor etykiet `labels`) oraz deklaracje funkcji współdzielonych między modułami.
* **`main.cu`** — uruchamia walidację parametrów wywołania (`parseArgs`), wypisuje wybrany algorytm, steruje kolejnymi fazami (wczytanie danych, uruchomienie `runCPU`/`runGPU1`/`runGPU2`, zapis wyników) oraz raportuje czasy faz I/O i całkowity czas wykonania programu.
* **`io.cpp`** — realizuje obsługę błędnych argumentów linii poleceń (`parseArgs`, `printUsage`), wczytywanie zbiorów tekstowych (`fscanf`) i binarnych (`fread` porcjami po 65 536 punktów) z jednoczesną transpozycją AoS $\rightarrow$ SoA i indeksowaniem w typie `size_t`, inicjalizację centroidów pierwszymi $k$ punktami oraz buforowany (1 MB) zapis pliku wynikowego funkcją `fprintf`.
* **`cpu.cpp`** — zawiera referencyjną, jednowątkową implementację algorytmu k-means (`runCPU`), wypisującą w każdej iteracji jej numer oraz liczbę zmian przypisań, a po zakończeniu czas fazy obliczeń.
* **`gpu1.cu`** — zawiera ręcznie napisany kernel CUDA (`kmeansKernel`) oraz funkcję sterującą `runGPU1`: alokację pamięci VRAM i transfer CPU $\rightarrow$ GPU, dopasowanie rozmiaru siatki bloków do liczby SM karty (pętla *grid-stride*), wykorzystanie pamięci stałej `__constant__` na centroidy oraz redukcję blokową w `__shared__` z atomowym zrzutem do pamięci globalnej, aktualizację centroidów po każdej iteracji, transfer GPU $\rightarrow$ CPU oraz kontrolę błędów makrem `CUDA_CHECK`.
* **`gpu2.cu`** — zawiera implementację `runGPU2` opartą na **NVIDIA Thrust**: przechowuje dane w `thrust::device_vector`, wyznacza przypisania i sumuje liczbę zmian przez `thrust::transform_reduce` na `thrust::counting_iterator` (funktor `AssignPointFunctor` korzystający z `__constant__`), a następnie aktualizuje centroidy bez sortowania danych za pomocą `thrust::count` oraz `thrust::inner_product` (funktor `MaskedCoordFunctor`). Raportuje osobne czasy transferów i obliczeń oraz sprawdza wywołania API CUDA makrem `CUDA_CHECK`.
* **`Makefile`** — kompiluje moduły źródłowe do oddzielnych plików obiektowych (`.o`) z optymalizacją `-O3 -std=c++17 -arch=native` i łączy je w plik wykonywalny `KMeans` (oraz udostępnia cel `make clean`).

---

## 7. Instrukcja kompilacji, uruchamiania i weryfikacji

### Kompilacja
```bash
make clean
make
```

### Uruchamianie (format binarny `bin`)
```bash
./KMeans bin cpu  dane/points_5mln_4d_5c.dat out_cpu.txt
./KMeans bin gpu1 dane/points_5mln_4d_5c.dat out_gpu1.txt
./KMeans bin gpu2 dane/points_5mln_4d_5c.dat out_gpu2.txt
```

### Uruchamianie (format tekstowy `txt` oraz przekierowanie `stdout` do pliku)
```bash
./KMeans txt gpu1 dane/points_5mln_4d_5c.txt out_gpu1_txt.txt > log_gpu1_txt.txt
./KMeans txt gpu2 dane/points_5mln_4d_5c.txt out_gpu2_txt.txt > log_gpu2_txt.txt
./KMeans txt cpu  dane/points_5mln_4d_5c.txt out_cpu_txt.txt  > log_cpu_txt.txt
```

### Weryfikacja poprawności wyników (`diff`)
Brak wyjścia z poniższych poleceń oznacza pełną zgodność wyników (z pominięciem różnic w białych znakach / końcach linii):
```bash
diff -w -q out_cpu.txt  dane/results_5mln_4d_5c.txt
diff -w -q out_gpu1.txt dane/results_5mln_4d_5c.txt
diff -w -q out_gpu2.txt dane/results_5mln_4d_5c.txt
diff -w -q out_cpu.txt  out_gpu1.txt
diff -w -q out_gpu1.txt out_gpu2.txt
```

### Testy walidacji argumentów CLI (oczekiwana instrukcja użycia i kod wyjścia `!= 0`)
```bash
./KMeans
./KMeans bin GPU1 dane/points_5mln_4d_5c.dat out_test.txt
./KMeans BIN gpu1 dane/points_5mln_4d_5c.dat out_test.txt
./KMeans csv gpu1 dane/points_5mln_4d_5c.dat out_test.txt
```

### Sprzątanie plików tymczasowych po testach
```bash
rm -f out_*.txt log_*.txt
```
-----
## 8. Wyniki testów i porównanie wydajności

### Środowisko testowe
* **Serwer:** `gpunode3`
* **GPU:** NVIDIA Tesla T4 (15360 MiB VRAM)
* **CPU:** Intel(R) Xeon(R) CPU E5649 @ 2.53 GHz
* **Weryfikacja poprawności:**
  * dla zbioru bazowego (`5 000 000` punktów, `d = 4`, `k = 5`, zbieżność po 44 iteracjach `0..43`) wszystkie warianty (`cpu`, `gpu1`, `gpu2` dla `bin` oraz `gpu1` dla `txt`) dały identyczny przebieg liczby zmian oraz pusty wynik `diff -w -q` względem pliku wzorcowego `dane/results_5mln_4d_5c.txt`,
  * dla testu maksymalnych wymiarów (`2 000 000` punktów, `d = 20`, `k = 20`, 100 iteracji `0..99`) oraz pełnego testu maksymalnej skali ze specyfikacji (`50 000 000` punktów, `d = 20`, `k = 20`, plik 8 GB, 100 iteracji `0..99`) warianty `gpu1` i `gpu2` uzyskały identyczne wyniki (`diff -w -q` pusty),
  * błędne wywołania CLI (brak argumentów, wielkie litery `GPU1`, nieobsługiwany format `csv`, brak pliku wejściowego) kończą się komunikatem błędu i kodem wyjścia `1`.

### 1. Zbiór bazowy: `points_5mln_4d_5c.dat` (`N = 5 000 000`, `d = 4`, `k = 5`, format `bin`)

| Metoda | Wczytanie [s] | Transfer CPU→GPU [s] | Obliczenia [s] | Transfer GPU→CPU [s] | Zapis [s] | Czas całkowity [s] | Przyspieszenie obliczeń vs CPU | Przyspieszenie całkowite vs CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **cpu** | 0.163 | — | 9.846 | — | 0.780 | 10.789 | 1.00× | 1.00× |
| **gpu1** | 0.165 | 0.467 | **0.341** | 0.005 | 0.891 | **1.873** | **28.87×** | **5.76×** |
| **gpu2** | 0.164 | 0.402 | 0.698 | 0.006 | 0.784 | 2.054 | 14.11× | 5.25× |

### 2. Porównanie formatów wejściowych (`bin` vs `txt` dla `gpu1`, `N = 5 000 000`, `d = 4`, `k = 5`)

| Format | Wczytanie [s] | Transfer CPU→GPU [s] | Obliczenia [s] | Transfer GPU→CPU [s] | Zapis [s] | Czas całkowity [s] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **bin** | **0.165** | 0.467 | 0.341 | 0.005 | 0.891 | **1.873** |
| **txt** | 8.341 | 0.468 | 0.350 | 0.005 | 0.851 | 10.019 |

### 3. Test maksymalnych wymiarów i klastrów (`N = 2 000 000`, `d = 20`, `k = 20`, 100 iteracji, format `bin`)

| Metoda | Wczytanie [s] | Transfer CPU→GPU [s] | Obliczenia [s] | Transfer GPU→CPU [s] | Zapis [s] | Czas całkowity [s] | Przyspieszenie obliczeń vs `gpu2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **gpu1** | 0.384 | 0.508 | **1.914** | 0.004 | 0.281 | **3.095** | **9.74×** |
| **gpu2** | 0.394 | 0.370 | 18.646 | 0.004 | 0.275 | 19.689 | 1.00× |

### 4. Test maksymalnej skali ze specyfikacji (`N = 50 000 000`, `d = 20`, `k = 20`, plik 8 GB, 100 iteracji, format `bin`)

| Metoda | Wczytanie [s] | Transfer CPU→GPU [s] | Obliczenia [s] | Transfer GPU→CPU [s] | Zapis [s] | Czas całkowity [s] | Przyspieszenie obliczeń vs `gpu2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **gpu1** | 50.275 | 3.589 | **53.426** | 0.140 | 6.348 | **113.788** | **3.62×** |
| **gpu2** | 23.839 | 3.889 | 193.410 | 0.119 | 6.959 | 228.224 | 1.00× |

### Wnioski
* **Porównanie `gpu1` vs `gpu2`:** własny kernel CUDA (`gpu1`) z pamięcią `__shared__`, `__constant__`, pętlą *grid-stride* oraz szablonem `template <int D>` (`pt[D]` w rejestrach i `#pragma unroll`) jest wyraźnie szybszy od wariantu opartego na Thrust (`gpu2`) w każdym scenariuszu: **2.05×** na zbiorze bazowym (`0.341 s` vs `0.698 s`), **9.74×** przy `2 mln × 20D × 20K` (`1.914 s` vs `18.646 s`) oraz **3.62×** przy maksymalnej skali `50 mln × 20D × 20K` (`53.426 s` vs `193.410 s`). Wynika to z faktu, że `gpu1` odczytuje współrzędne punktów z VRAM raz na iterację, łącząc przypisanie do klastrów z lokalną redukcją w `__shared__`, podczas gdy `gpu2` wykonuje w każdej iteracji `k` wywołań `thrust::count` i `k * d` wywołań `thrust::inner_product` (dla `d = 20, k = 20` daje to 420 osobnych przebiegów po pamięci w jednej iteracji).
* **Skalowalność do 50 mln punktów (8 GB danych):** oba warianty GPU poprawnie obsługują górne limity specyfikacji (`N = 50 mln`, `d = 20`, `k = 20`) bez przepełnienia indeksów (`size_t`) i bez błędów alokacji VRAM na karcie Tesla T4 (15 GiB). Transfer 8 GB danych przez PCIe zajmuje `~3.6–3.9 s`, a główną zmienną w czasie całkowitym poza obliczeniami jest odczyt dyskowy 8 GB pliku (`50.3 s` przy zimnym buforze vs `23.8 s` przy kolejnym uruchomieniu z cache systemu operacyjnego).
* **Wpływ operacji I/O i formatu wejściowego:** na zbiorze bazowym dla `gpu1` w trybie `bin` same obliczenia (`0.341 s`) stanowią mniej niż 20% czasu całkowitego (`1.873 s`), a dominuje tekstowy zapis wyników (`~0.8–0.9 s`) i jednorazowy transfer na GPU. Odczyt binarny (`0.165 s`) jest ponad **50× szybszy** niż parsowanie równoważnego pliku tekstowego (`8.341 s`), przy praktycznie identycznym czasie obliczeń na GPU (`0.341 s` vs `0.350 s`).

---

## 9. Uruchamianie testów automatycznych

W katalogu `testy/` znajdują się skrypty bashowe automatyzujące weryfikację poprawności, obsługi błędów oraz wydajności. Wszystkie skrypty należy uruchamiać z głównego katalogu projektu po wcześniejszym skompilowaniu programu (`make -j4`).

Najpierw nadaj skryptom prawa do wykonywania (jednorazowo):

```bash
chmod +x testy/*.sh
```

Dostępne testy:

| Skrypt | Zakres testu | Wymagane zasoby |
| :--- | :--- | :--- |
| `./testy/test_basic.sh` | Uruchamia `cpu`, `gpu1`, `gpu2` na zbiorze `dane/points_5mln_4d_5c.dat` (`bin`) oraz `gpu1` na `dane/points_5mln_4d_5c.txt` (`txt`) i weryfikuje wyniki przez `diff -w -q` z `dane/results_5mln_4d_5c.txt`. | Standardowe |
| `./testy/test_cli.sh` | Sprawdza walidację argumentów CLI (brak argumentów, wielkość liter `GPU1`, błędny format `csv`, nieistniejący plik) i poprawny kod wyjścia `1`. | Minimalne |
| `./testy/test_stress_20d.sh` | Generuje w `/tmp` zbiór `2 mln × 20D × 20K` (~320 MB, 100 iteracji), porównuje `gpu1` z `gpu2` przez `diff -w -q` i usuwa pliki tymczasowe. | ~0.5 GB w `/tmp` |
| `./testy/test_max_50m.sh` | Generuje w `/tmp` maksymalny zbiór ze specyfikacji `50 mln × 20D × 20K` (8 GB, 100 iteracji), porównuje `gpu1` z `gpu2` przez `diff -w -q` i usuwa pliki tymczasowe. | ≥10 GB w `/tmp`, ≥10 GB RAM i VRAM |

Przykładowe uruchomienie podstawowego pakietu weryfikacyjnego:

```bash
make -j4
./testy/test_cli.sh
./testy/test_basic.sh
./testy/test_stress_20d.sh
```
