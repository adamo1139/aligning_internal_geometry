# aligning_internal_geometry

Eksperyment mierzy zgodność wewnętrznych reprezentacji dwóch niezależnie trenowanych modeli Poziomka i wyznacza transformacje zachowujące funkcję modelu. [Plan eksperymentu](PLAN.md) opisuje pomiary, kontrole i budżet do 1000 GPU-h RTX 3090 Ti.

Aktualna para pomiarowa to `Poziomka-Baza-2026-09-05-routing-fixed` i `poziomka_5_2309_4_iter35200-alpha-router-repaired`. W skryptach `expert_load.py`, `pilot.py`, `probe_embeddings.py` i `weight_baseline.py` wybiera ją opcja `--repaired`. Wyniki opisujące stały wybór ekspertów 0–3 dotyczą oryginalnego eksportu alfy. [Porównanie naprawionych eksportów](#pomiary-po-naprawie-routerów)

Pierwszy pomiar porównuje dopasowanie embeddingów przy użyciu permutacji, permutacji ze znakami i ortogonalnego przekształcenia Procrustesa. Skrypt wymaga Pythona, NumPy i SciPy. Argument wskazuje katalog zawierający oba checkpointy w podkatalogach o nazwach podanych w planie.

```bash
python probe_embeddings.py /sciezka/do/katalogu_z_modelami
```

## Pilot symetrii komponentów

`pilot.py` testuje rzeczywiste wagi gęstego SwiGLU, routera grupowego, jednego eksperta routowanego i eksperta współdzielonego z obu checkpointów. Wejściami są rozłączne próbki embeddingów poddane RMSNorm z mnożnikiem danego bloku. To kontrolowane sondy komponentów. Pomiar aktywacji kontekstowych i test logitów całego modelu stanowią kolejne etapy planu.

Pilot losuje ortogonalną zmianę bazy wejścia oraz permutację jednostek. Dla routera zachowuje strukturę grup i natywne top-k. Na części dopasowującej odzyskuje permutację z korelacji aktywacji, a na osobnych tokenach mierzy korelację i kontrolę z przesuniętymi parami. Rejestruje także zgodność funkcji po przepisaniu wag, zgodność zestawów routowanych ekspertów i remisy na granicy selekcji. Macierz ortogonalna jest w tym teście znana. Obliczenia używają FP32.

Wymagane są Python, PyTorch, safetensors, NumPy i SciPy. Uruchomienie na machinie:

```bash
python pilot.py /sciezka/do/modeli --gpus 0 > pilot.json
```

Opcja `--cpu` uruchamia ten sam test na CPU. Na rigdze po zakończeniu treningu wybierz `--gpus 1 2 3 4 5 6 7`. Numery odnoszą się do nvidia-smi. Launcher rozdziela niezależne pary model–komponent między procesy z pojedynczą widoczną kartą i odrzuca fizyczną GPU 0 na hoście rigga. Przy odziedziczonym CUDA_VISIBLE_DEVICES lista dozwolonych urządzeń musi zawierać ich pełne UUID. Flagi `--model`, `--layer` i `--expert` wybierają podzbiór pomiarów.

Raport JSON trafia na stdout. Kod zakończenia 1 z kompletnym raportem oznacza niespełnione kryterium kontroli. Wymagamy odzyskania całej permutacji, średniej korelacji co najmniej 0,999, błędu wyjścia co najwyżej 0,0001 i zgodności zestawów ekspertów na co najmniej 99% pozycji. Progi są robocze dla kontrolowanych sond w FP32.

### Pierwszy wynik na RTX 5080

Przy seed 37, 256 tokenach do dopasowania i 128 odłożonych procedura odzyskała wszystkie wylosowane permutacje w obu modelach dla prób z warstwami MoE 1 i 2. Względny błąd wyjść badanych SwiGLU był poniżej 1,5 × 10⁻⁶. Router Bazy zachował zestaw ekspertów dla wszystkich prób w obu warstwach, a router alfy w warstwie 2 również osiągnął pełną zgodność.

W warstwie 1 alfy po cofnięciu permutacji wartości selekcji były identyczne, lecz zestaw ekspertów zgadzał się tylko w 45 z 384 pozycji. Remis wystąpił na granicy wyboru grup w 384 pozycjach, a na granicy wyboru ekspertów w 383. Maksimum modułu wagi tego routera w lokalnym pliku wynosi około 1,06 × 10³⁷. Dla tej warstwy kontrola równoważności routingu kończy się błędem. Wpływ remisów na naturalnych stanach kontekstowych wymaga osobnego pomiaru.

## Rozkład pracy ekspertów

`expert_load.py` wykonuje pełny przebieg dekodera i odczytuje identyfikatory ekspertów użytych przez natywny router na każdej pozycji. Przyjmuje lokalne checkpointy z ich kodem modelu, bibliotekę Transformers oraz jeden lub więcej dokumentów UTF-8. Każdy dokument jest tokenizowany osobno i dzielony na kolejne okna bez paddingu i dodatkowych tokenów specjalnych. Domyślna długość okna to 512. Każde okno zaczyna nowy kontekst.

```bash
python expert_load.py /sciezka/do/modeli tekst1.txt tekst2.txt --gpus 0 > expert_load.json
```

Zasady wyboru GPU są takie same jak dla pilota. Procesy rozdzielają okna między karty i sumują surowe liczniki przed obliczeniem miar. JSON zawiera skróty dokumentów, liczbę tokenów i pełny histogram 128 ekspertów w każdej warstwie MoE. Indeks w tablicy `counts` jest identyfikatorem eksperta. `cv` to odchylenie standardowe liczników podzielone przez średnią (0 przy równym obciążeniu). `peak_over_mean` to stosunek obciążenia najbardziej zajętego eksperta do średniej (1 przy równym obciążeniu). `unused` oznacza ekspertów bez wywołań w danej próbce. Ekspert współdzielony wykonuje jedno przypisanie na token w każdej warstwie MoE i jest raportowany osobno. Warstwa 0 zawiera gęsty MLP.

### Wynik dla trzech lokalnych tekstów

Na RTX 5080 zmierzyliśmy 4278 tokenów z plików tekst1.txt, tekst2.txt i tekst3.txt w 10 oknach o długości do 512. W warstwach 6 i 9 alfy wszystkie tokeny wybrały te same cztery identyfikatory w obrębie danej warstwy. W Bazie największa liczba ekspertów bez przypisań wyniosła 64 w warstwie 4. Wnioski dotyczą tej próbki. Pełne liczniki i skróty plików wejściowych są w [raporcie JSON](results/expert_load_pilot.json).

![Rozkład liczby przypisań do ekspertów względem średniej każdej warstwy](results/expert_load_pilot.png)

### Pomiar na 1000 polskich tekstach

Oba modele przetworzyły 1000 identycznych okien po 512 tokenów na RTX 5080, w partiach po 4. Każde okno pochodzi z innej pierwszej niepustej odpowiedzi asystenta w v12_validation/chunk_00000.parquet. Losujemy rekordy i początek pełnego okna z ziarnem 37, sprawdzamy zgodność tokenów po dekodowaniu, unikalność rekordu, tekstu i okna oraz wynik detekcji polskiego w oknie (langdetect, próg 0,99). Dobór obejmuje odpowiedzi mające przynajmniej 512 tokenów. [Manifest](results/pl1000_manifest.json) · [Liczniki ekspertów](results/expert_load_pl1000.json)

```bash
python sample_polish.py ../v12_validation/chunk_00000.parquet /sciezka/do/modeli/Poziomka-Baza-2026-09-05/tokenizer.json /tmp/pl1000
python expert_load.py /sciezka/do/modeli /tmp/pl1000/*.txt --gpus 0 --one-full-window --batch-size 4 > expert_load_pl1000.json
```

Sampler wymaga dodatkowo pyarrow i langdetect. W warstwach 6 i 9 alfy wszyscy czterej eksperci o ID 0–3 dostali po 512 000 tokenów, a pozostali po zero. W warstwie 1 alfy liczba ekspertów bez wywołań spadła z 61 na trzech tekstach do 2 na tej próbce. W Bazie maksymalnie 48 ekspertów pozostało bez wywołań w jednej warstwie (warstwy 4 i 8).

![Rozkład pracy w 15 warstwach MoE obu modeli na 1000 dokumentach](results/expert_load_pl1000.png)

## Dopasowanie ekspertów według wag

`weight_baseline.py` wyznacza dwie mapy alfa → Baza metodą opisaną w planie, adaptując algorytm Tran i in. Wykorzystuje implementację CPU i numeryczne porównanie kosztów w float64. Pilot używa wstępnej bazy z embeddingów i wspólnego rzutu rzędu 32 dla macierzy Grama. Skrypt wypisuje mapy kandydackie, odsetek jednakowych przypisań i liczbę wierszy kosztu stałych w precyzji obliczeń. W takich wierszach wybór pary wynika z ograniczeń lub rozstrzygnięcia remisu. W warstwie 1 alfy dotyczy to wszystkich 128 wierszy kosztu routera. [Mapy dla warstw 1, 2, 6 i 9](results/weight_maps_embedding_r32.json)

```bash
OPENBLAS_NUM_THREADS=2 python weight_baseline.py /sciezka/do/modeli --layers 1 2 6 9
python -m unittest test_weight_baseline
```

### Wagi nadawane ekspertom przez router

Opcja `--router-weights` zbiera współczynniki z wyjścia bramki po selekcji, normalizacji i skalowaniu. Każda warstwa ma 128 średnich warunkowych `mean_when_selected`, ich odchylenia `std_when_selected` i średnie ze wszystkich tokenów `mean_per_token` (waga zero przy pominięciu eksperta). Wartość null w średniej warunkowej oznacza brak wywołań. Pole `example` zawiera rzeczywiste pary ID–waga dla jednej pozycji pierwszego okna, wspólnej dla obu modeli. Wagi mnożą wektor wyjściowy danego MLP. Wielkość ważonego wektora zależy również od samego MLP.

Na 512 000 tokenów w warstwach 6 i 9 alfy eksperci 0–3 każdy dostawali stale 0,625. W warstwie 6 Bazy na tokenie „nego” (ID 428, pozycja 127 w pierwszym oknie) dwaj eksperci tej samej grupy dostali odpowiednio 0,980117 (ID 75) i 0,000084 (ID 66). W warstwie 14 alfy na trzech pozycjach wszystkie cztery zwrócone wagi wyniosły zero. [Pełny raport](results/router_weights_pl1000.json)

![Wagi ekspertów dla pojedynczego tokenu oraz średnie warunkowe w każdej warstwie](results/router_weights_pl1000.png)

Wykres można odtworzyć poleceniem `python plot_router_weights.py results/router_weights_pl1000.json results/router_weights_pl1000.png`.

## Pomiary po naprawie routerów

Wszystkie cztery eksporty oceniono na jednej RTX 5080 w BF16, na tych samych 1000 oknach polskojęzycznych odpowiedzi, po 512 tokenów, w partiach po 4. Każde okno wnosi 512 pozycji routingu i 511 predykcji następnego tokenu. Sprawdzono zgodność skrótów dokumentów oraz wszystkich liczników pierwotnego przebiegu. NLL to średnia strata w natach na przewidywany token; PPL = exp(NLL).

| Model | NLL przed → po | PPL przed → po | Okna z niższą stratą po naprawie |
|---|---:|---:|---:|
| Alfa | 3,137865 → 2,711370 | 23,0546 → 15,0499 | 919 / 1000 |
| Baza | 2,195405 → 2,196581 | 8,9836 → 8,9942 | 404 / 1000 |

Przedziały 95% dla zmiany NLL (po minus przed) uzyskano z 5000 sparowanych losowań całych dokumentów ze zwracaniem, z ziarnem 37. Dla alfy przedział wynosi [−0,45144; −0,39997], a dla Bazy [+0,00085; +0,00149]. Wynik Bazy dotyczy zmiany sumy dwóch wyników na sumę szesnastu podczas wyboru grup. [Porównanie jakości](results/repair_quality_comparison.json) · [Wyniki obu nowych eksportów](results/repaired_pl1000.json)

| Warstwa z odzyskanym routerem alfy | Eksperci z co najmniej jednym przypisaniem przed → po (ze 128) |
|---|---:|
| 1 | 126 → 62 |
| 5 | 126 → 43 |
| 6 | 4 → 49 |
| 9 | 4 → 62 |
| 10 | 128 → 68 |
| 14 | 128 → 123 |

W naprawionej alfie w warstwie 6 każdy z czterech najczęstszych ekspertów (11, 51, 6, 48) dostał 94–96% tokenów. Dawna stała czwórka 0–3 nie dostała żadnego przypisania w warstwach 6 ani 9. W obu poprawionych eksportach na każdej pozycji i w każdej warstwie suma wag była zgodna ze skalą 2,5 w tolerancji pomiaru. [Porównanie obciążenia](results/repair_load_comparison.png) · [Wagi poprawionych routerów](results/repaired_router_weights.png)

Kontrole komponentów w FP32 na CPU odzyskały wszystkie zasadzone permutacje w warstwach MoE 1, 2, 5, 6, 9, 10 i 14 obu eksportów. We wszystkich badanych routerach zbiory wybranych ekspertów były zgodne po cofnięciu permutacji. W dopasowaniu parametrów alfy do Bazy koszt routera warstwy 1 ma teraz 0 stałych wierszy (wcześniej 128). Nadal trzeba zweryfikować funkcjonalną jakość przypisań. Pomiar na embeddingach dał ponownie cosinus 0,37651 po Procrustesie. [Kontrole](results/repaired_controls.json) · [Mapy z wag](results/repaired_weight_maps.json)

```bash
python expert_load.py /sciezka/do/modeli /tmp/pl1000/*.txt --gpus 0 --one-full-window --batch-size 4 --score-text --router-weights --repaired > repaired.json
python expert_load.py /sciezka/do/modeli /tmp/pl1000/*.txt --gpus 0 --one-full-window --batch-size 4 --score-text > original.json
```

## Baza po mid-trainie 2B

Na RTX 5080 oceniliśmy lokalny eksport Poziomka-Baza-Midtrain2B-2026-11-30 względem Bazy routing-fixed na tej samej próbce 1000 polskojęzycznych odpowiedzi. Zgodność potwierdzono skrótami okien i identycznym plikiem tokenizer.json. Każdy dokument wniósł 512 pozycji routingu i 511 przewidywań następnego tokenu. Oba eksporty w BF16 wybierają 2 z 8 grup po 16 ekspertów. Na wejściu kontrolnym natywny kod obu wybrał grupy 1 i 2. Pierwotny eksport liczący wynik z dwóch najlepszych ekspertów wybrał grupy 0 i 1.

| Miara | Baza routing-fixed | Midtrain2B |
|---|---:|---:|
| Średnia NLL | 2,19658 | 1,98634 |
| Perplexity | 8,9942 | 7,2888 |
| CV liczby przypisań, średnia po warstwach | 1,489 | 0,451 |
| Liczba aktywnych grup w warstwie, min–max | 5–8 | 8–8 |

Strata spadła na 828 z 1000 dokumentów. Średnia zmiana NLL wyniosła −0,21024 nata na token, a 95% przedział z 5000 sparowanych prób bootstrapowych po dokumentach z ziarnem 37 to [−0,22547; −0,19508]. We wszystkich 15 warstwach zmalał współczynnik zmienności obciążenia. Porównanie obejmuje cały checkpoint po treningu, w tym zmianę rope_theta z 84 000 na 640 000. Próbka sprawdza konteksty o długości 512 tokenów. [Dane pomiarowe](results/midtrain2b_pl1000.json) · [Rozkład wyboru grup](results/midtrain2b_groups.png)

```bash
python expert_load.py /sciezka/do/modeli /tmp/pl1000/*.txt --model Poziomka-Baza-Midtrain2B-2026-11-30 --gpus 0 --batch-size 4 --one-full-window --score-text --router-weights > midtrain2b.json
```
