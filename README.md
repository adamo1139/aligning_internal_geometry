# aligning_internal_geometry

Eksperyment mierzy zgodność wewnętrznych reprezentacji dwóch niezależnie trenowanych modeli Poziomka i wyznacza transformacje zachowujące funkcję modelu. [Plan eksperymentu](PLAN.md) opisuje pomiary, kontrole i budżet do 1000 GPU-h RTX 3090 Ti.

Pierwszy pomiar porównuje dopasowanie embeddingów przy użyciu permutacji, permutacji ze znakami i ortogonalnego przekształcenia Procrustesa. Skrypt wymaga Pythona, NumPy i SciPy. Argument wskazuje katalog zawierający oba checkpointy w podkatalogach o nazwach podanych w planie.

```bash
python probe_embeddings.py /sciezka/do/katalogu_z_modelami
```
