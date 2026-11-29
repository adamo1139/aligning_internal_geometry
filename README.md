# aligning_internal_geometry

Eksperyment mierzy zgodność wewnętrznych reprezentacji dwóch niezależnie trenowanych modeli Poziomka i wyznacza transformacje zachowujące funkcję modelu. [Plan eksperymentu](PLAN.md) opisuje pomiary, kontrole i budżet do 1000 GPU-h RTX 3090 Ti.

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
