# Plan pomiaru i dopasowania wewnętrznych reprezentacji Poziomek

## Cel i zakres

Wyznaczamy mapę z układu współrzędnych alfy do układu Bazy. Mierzymy, które reprezentacje, głowice, grupy ekspertów, eksperci i neurony mają powtarzalne odpowiedniki na nowych dokumentach. Etap kończy się testem równoważności geometrycznie przekształconej alfy i raportem jakości map. Interpolacja wag pozostaje poza zakresem tego eksperymentu.

Modelem odniesienia jest [Poziomka-Baza-2026-09-05](https://huggingface.co/cpral/Poziomka-Baza-2026-09-05), a modelem dopasowywanym [poziomka_5_2309_4_iter35200-alpha](https://huggingface.co/adamo1139/poziomka_5_2309_4_iter35200-alpha). Oba mają 16 bloków i strumień rezydualny o szerokości 2048. Pierwszy blok zawiera gęsty MLP, a kolejne 15 bloków zawiera MoE. Wszystkie 5937 tensorów mają odpowiadające sobie nazwy i kształty, a pliki tokenizer.json są identyczne bajt w bajt.

Każdy router wybiera 2 z 8 grup po 16 ekspertów. Baza aktywuje wszystkich 32 ekspertów w wybranych grupach, alfa aktywuje 4. Podczas pomiarów każdy model korzysta z własnego routingu.

## Punkt wyjścia

[Pomiar embeddingów](probe_embeddings.py) dopasowuje transformację na 8192 identyfikatorach tokenów i liczy średni cosinus dla kolejnych 2048 rozłącznych identyfikatorów. Poniżej wyniki uzyskane na lokalnych checkpointach.

| Transformacja alfy | Cosinus na odłożonych tokenach |
|---|---:|
| Oryginalne współrzędne | 0,10123 |
| Permutacja | 0,13460 |
| Permutacja ze znakami | 0,14032 |
| Ortogonalny Procrustes | 0,37651 |
| Kontrola z przesuniętymi parami po dopasowaniu ortogonalnym | 0,01248 |

Wynik dotyczy warstwy wejściowej. Zgodność na kolejnych głębokościach wymaga pomiaru na aktywacjach kontekstowych.

## 1. Pilot i kontrola ze znanym rozwiązaniem

Na kopię jednego modelu nakładamy znaną zmianę bazy rezydualnej oraz losowe dozwolone permutacje grup KV, głowic Q, grup MoE, ekspertów i neuronów SwiGLU. Procedura dopasowania dostaje aktywacje obu wersji, a znane mapy służą wyłącznie do oceny.

- Sprawdzamy każdą rodzinę transformacji oddzielnie, potem ich złożenie. Mierzymy błąd logitów, zmiany identyfikatorów po cofnięciu permutacji i margines na granicy wyboru grup lub ekspertów. Odchylenia porównujemy z błędem numerycznym przy danej precyzji.
- Mierzymy odsetek odzyskanych par i błąd działania odzyskanej macierzy na odłożonych stanach. Dla praktycznie równoważnych jednostek zapisujemy również koszt alternatywnego przypisania.
- Kontrolę ujemną budujemy przez przetasowanie par dokumentów między modelami, zachowując rozkład aktywacji każdego modelu.
- Mierzymy przepustowość, szczytowe zużycie VRAM i RAM oraz ilość zapisywanych danych na bloku gęstym i jednym bloku MoE. Z tego wyliczamy koszt docelowej próbki.

Warunkiem skalowania na cały model jest poprawny test równoważności i odzyskanie znanej mapy tam, gdzie próbka rozróżnia jednostki.

## 2. Dane i zbieranie aktywacji

Początkowy budżet danych to 2 mln tokenów do dopasowania, 250 tys. do wyboru wariantów i 500 tys. do końcowej oceny. Usuwamy bliskie duplikaty i dzielimy korpus po dokumentach. Oba modele otrzymują identyczne identyfikatory tokenów, granice dokumentów i pozycje. Uwzględniamy dłuższe konteksty. Jeżeli korpus reprezentuje polszczyznę ogólną, dialog i tekst techniczny, raportujemy również każdą domenę osobno.

Każdy proces roboczy uruchamia modele kolejno na swojej karcie. Akumulujemy statystyki strumieniowo i zapisujemy pełne wektory tylko dla ustalonej próbki pozycji. Dla attention próbkujemy pozycje zapytań, zachowując ich pełne rozkłady po wcześniejszych tokenach. Zapisujemy manifest dokumentów, pozycji, podziałów i ziaren losowych, aby oba przebiegi i późniejsze powtórzenia używały właściwych par.

## 3. Globalna geometria strumienia rezydualnego

Zbieramy sparowane stany na wejściach 16 bloków i na wyjściu stosu. Dla każdej głębokości liczymy H_alfaᵀ H_baza, normalizujemy wkład głębokości i agregujemy macierze. Porównujemy identyczność, permutację, permutację ze znakami i ortogonalny Procrustes. W każdym wariancie wyznaczamy jedną globalną transformację, wspólną dla składników połączeń rezydualnych. Osobne dopasowania dla poszczególnych głębokości służą do oceny kosztu tego ograniczenia.

Przed wpisaniem pełnej transformacji ortogonalnej w wagi wchłaniamy mnożnik γ każdej normy pre-RMSNorm w kolumny wszystkich projekcji czytających jej wyjście i ustawiamy γ na jedynki. Dotyczy to także routera, wszystkich ekspertów i normy przed lm_head. Transformujemy wejścia i wyjścia projekcji zgodnie z kierunkiem zmiany bazy. Normy Q/K działają wewnątrz głowic.

Na odłożonych dokumentach raportujemy cosinus i względny błąd rekonstrukcji dla każdej głębokości. Osobno mierzymy zgodność przyrostów attention i MLP przed dodaniem połączenia rezydualnego. Pokazuje to, ile zgodności całego stanu pochodzi z obliczeń danego bloku.

## 4. Hierarchiczne przypisanie głowic, ekspertów i neuronów

### Attention z GQA i częściowym RoPE

Porównujemy rozkłady uwagi na tych samych zapytaniach oraz wkład każdej głowicy po odpowiadającym jej fragmencie projekcji wyjściowej we wspólnej bazie. Dla każdej kandydackiej pary grup KV rozwiązujemy przypisanie 4 × 4 głowic Q. Suma wyników najlepszych par Q daje wynik pary grup KV, z którego wyznaczamy przypisanie 4 × 4 grup KV. Permutujemy całe głowice w odpowiednich częściach scalonej projekcji QKV i odpowiadające im kolumny projekcji wyjściowej. Zachowujemy pary częstotliwości RoPE.

### Router i funkcje ekspertów

Na tych samych pozycjach porównujemy ciągłe wyniki ekspertów przed wyborem top-k, wyniki selekcji z expert_bias i częstości wyboru grup. Na wspólnej próbce tokenów mierzymy także wyjścia wszystkich ekspertów, w tym pominiętych przez router. Wykonujemy dwa pomiary funkcji eksperta.

1. Każdy ekspert dostaje naturalny stan swojego modelu z tej samej pozycji tekstu. Badamy zgodność roli eksperta podczas inferencji.
2. Obaj eksperci dostają ten sam stan rezydualny wyrażony w odpowiednich bazach, z uwzględnieniem właściwych norm wejściowych. Badamy zgodność ich funkcji pod kontrolowanym wejściem.

Dla każdej kandydackiej pary grup rozwiązujemy przypisanie 16 × 16 ekspertów, potem przypisanie 8 × 8 grup. Porównujemy mapy uzyskane z samego routingu, z samych wyjść i z obu sygnałów. Wagi sygnałów wybieramy na walidacji. Z ekspertem przenosimy jego wiersz routera i expert_bias. Eksperta współdzielonego porównujemy z jego odpowiednikiem oddzielnie.

### Porównanie z dopasowaniem w przestrzeni wag

Algorytm 1 Tran i in. wyznacza dwie konkurencyjne mapy kolejności ekspertów. Pierwszą buduje z odległości parametrów routera, drugą z odległości macierzy Grama ekspertów. Następnie dopasowuje neurony wewnątrz wybranych par. Eksperyment WikiText-103 wykorzystuje bazowy checkpoint i osobne dostrajanie MoE. W Poziomkach najpierw wyrażamy wagi w oszacowanej wspólnej bazie rezydualnej. [Artykuł, sekcje 5.2–5.3](https://arxiv.org/pdf/2509.11348v2) · [Kod referencyjny dla WikiText-103](https://github.com/MLResearchX/lmc-moe/blob/402e77b707e137deee05a3599f84fa19a83ff8d2/src/wikitext103/expert_matching.py)

W routerze Poziomki używamy surowych wag po wchłonięciu mnożnika RMSNorm. Centrowanie stosowane przez autorów wykorzystuje symetrię softmaksu. Poziomka używa sigmoidy i dodaje expert_bias po sigmoidzie. Bias dołączamy do cech kosztu i permutujemy z ekspertem. Dla SwiGLU liczymy osobne macierze Grama w osiach rezydualnych dla gate, up i down. Pilot rzutuje te osie na wspólną podprzestrzeń rzędu 32. Rozwiązujemy oba przypisania z ograniczeniem grupowym 8 × 16.

Porównujemy mapy wagowe z mapami wyznaczonymi z aktywacji. Raportujemy wiersze macierzy kosztu nierozróżniające kandydatów, stabilność względem rzędu projekcji i wyboru bazy oraz zgodność funkcji ekspertów na oddzielnych dokumentach. W etapie dopasowania neuronów porównamy korelacje aktywacji z jednym wspólnym przypisaniem dla wierszy gate i up oraz kolumn down opartym na sumie iloczynów skalarnych wag. [Referencyjna implementacja dopasowania osi](https://github.com/MLResearchX/lmc-moe/blob/402e77b707e137deee05a3599f84fa19a83ff8d2/src/weight_matching.py)

### Obciążenie ekspertów na naturalnych stanach

Dla każdego modelu i każdej warstwy MoE liczymy wystąpienia poszczególnych identyfikatorów w rzeczywistym wyjściu top-k. Jednostką pracy jest wykonanie eksperta dla jednego tokenu. Kontrolujemy sumę N × k dla N tokenów. Przy równomiernym podziale każdy ze 128 ekspertów otrzymuje średnio N × k / 128 przypisań. Raport zawiera pełny histogram, współczynnik zmienności, stosunek maksimum do średniej i liczbę ekspertów bez przypisań. Ekspert współdzielony obsługuje wszystkie tokeny i ma osobny licznik. Dla porównywalności oba modele czytają te same okna bez paddingu.

### Neurony SwiGLU

W każdej sparowanej parze ekspertów porównujemy aktywacje SiLU(gate(x)) · up(x) i wkład neuronu przez odpowiadającą mu kolumnę down_proj. Rozwiązujemy przypisanie 320 × 320 algorytmem węgierskim. Ta sama permutacja obejmuje wiersze gate_proj i up_proj oraz kolumny down_proj. Osobne mapy wyznaczamy dla ekspertów współdzielonych i 2048 neuronów gęstego MLP w pierwszym bloku.

## 5. Wiarygodność map i kryteria zakończenia

- **Generalizacja.** Na odłożonych dokumentach porównujemy uzyskane mapy z identycznością i losową permutacją respektującą te same ograniczenia architektury.
- **Powtarzalność.** Ponawiamy dopasowanie na różnych próbkach dokumentów. Dla przypisań raportujemy zgodność par, dla map ortogonalnych różnicę ich działania na tych samych odłożonych stanach.
- **Niejednoznaczność.** Mierzymy koszt najlepszego alternatywnego przypisania po wykluczeniu wybranej pary. Dla rzadkich ekspertów raportujemy liczbę naturalnych aktywacji.
- **Równoważność funkcjonalna.** Po złożeniu transformacji porównujemy logity i routing przekształconej alfy z oryginalną alfą przy top-4. Identyfikatory grup i ekspertów przeliczamy przez odwrotne mapy.

Rezultatem są mapy z jednoznacznym kierunkiem alfa → Baza, skrypt stosujący transformacje do checkpointu oraz raport per warstwa. Raport oddzielnie przedstawia jakość geometrycznego dopasowania do Bazy i dokładność zachowania funkcji alfy.

## Sprzęt i uruchamianie pomiarów

| Host | Sprzęt | Przeznaczenie |
|---|---|---|
| machina | 1 × RTX 5080 (Blackwell) | Implementacja, testy i pilot w trybie jednokartowym. |
| rigga | 8 × RTX 3090 Ti (Ampere) | Pomiary po zakończeniu bieżącego treningu. Do naprawy fizycznej GPU 0 używamy wyłącznie kart o indeksach 1–7 według nvidia-smi. |

Kod pomiarowy ma obsługiwać od 1 do 8 udostępnionych kart. Na rigdze launcher odczyta UUID zdrowych kart według indeksów nvidia-smi i przekaże wybraną listę przez CUDA_VISIBLE_DEVICES przed inicjalizacją CUDA. Lokalny indeks cuda:0 oznacza wtedy pierwszą udostępnioną kartę. Pełny przebieg ośmiokartowy na rigdze będzie możliwy po naprawie GPU 0.

Dzielimy manifest dokumentów na rozłączne części, po jednej na proces i kartę. Każdy proces musi mieścić pojedynczy checkpoint i własną partię na jednej karcie. Rozmiar partii dobieramy do pamięci urządzenia. Agregujemy sumy i liczby obserwacji ze wszystkich części przed normalizacją i rozwiązaniem przypisań. Zapewnia to tę samą definicję pomiaru przy jednej, siedmiu i ośmiu kartach.

Podstawowa ścieżka używa operacji PyTorch dostępnych na Ampere i Blackwell. Warianty przyspieszone mogą być wybierane po sprawdzeniu obsługi urządzenia. Na stałym małym manifeście porównamy liczbę i identyfikatory pozycji, statystyki, mapy oraz błąd logitów dla jednej RTX 5080, jednej RTX 3090 Ti i wielu RTX 3090 Ti. Różnice numeryczne ocenimy względem tolerancji wyznaczonej w pilocie. Testy na rigdze czekają na jej zwolnienie.

## Budżet w GPU-h RTX 3090 Ti

Czas kart sumujemy. Godzina pracy siedmiu kart kosztuje 7 GPU-h. Czas na RTX 5080 zapisujemy osobno. Do przeliczenia na ekwiwalent RTX 3090 Ti użyjemy przepustowości tego samego etapu na obu maszynach po wykonaniu pilota.

| Etap | Maks. GPU-h |
|---|---:|
| Pilot i kontrola ze znaną transformacją | 25 |
| Zbieranie aktywacji i geometria rezydualna | 125 |
| Attention i grupy GQA | 100 |
| Routery i porównanie funkcji ekspertów | 300 |
| Dopasowanie neuronów SwiGLU | 200 |
| Powtórzenia, pomiar końcowy i test równoważności | 150 |
| Rezerwa na małe pokrycie lub niestabilne wyniki | 100 |
| **Limit łączny** | **1000** |

Pierwszy kamień milowy to wynik kontroli pozytywnej oraz zmierzony koszt bloku gęstego i jednego bloku MoE. Rezerwę wykorzystujemy tam, gdzie zwiększanie próbki nadal poprawia stabilność przypisań na walidacji. Zbiór końcowy pozostaje odłożony do czasu ustalenia wariantu.

## Literatura

- Ainsworth, Hayase i Srinivasa opisują dopasowanie sieci modulo symetrie permutacyjne. [Git Re-Basin](https://arxiv.org/abs/2209.04836)
- Verma i Elbayad badają zgodne z architekturą permutacje Transformerów tekstowych z różnych inicjalizacji. [Merging Text Transformer Models from Different Initializations](https://arxiv.org/abs/2403.00986)
