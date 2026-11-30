# turkrag-bench

Türkçe RAG için uçtan uca retrieval benchmark'ı. TR-MTEB yalnızca embedding modellerini ölçer;
`turkrag-bench` ise **chunker × kök bulucu × arama yöntemi × embedding modeli** kombinasyonlarını
tam bir arama hattında ölçer.

*End-to-end retrieval benchmark for Turkish RAG. TR-MTEB scores embedding models; `turkrag-bench`
scores **chunker × stemmer × retriever × embedding model** combinations in a full retrieval
pipeline.*

📊 Sonuçlar / Results: [LEADERBOARD.md](LEADERBOARD.md)

## Kullanım / Usage

```bash
pip install "turkrag[bench,zemberek]"     # ya da repo içinde / or in the repo: uv sync --all-extras

turkrag-bench list                          # veri setleri, ızgara, modeller / datasets, grid, models
turkrag-bench run --limit-queries 50        # hızlı deneme / quick smoke run
turkrag-bench run                           # tam ızgara / full grid (CPU'da ~1 saat / ~1 h on CPU)
turkrag-bench run --models multilingual-e5-small --retrievers bm25,hybrid
turkrag-bench leaderboard                   # LEADERBOARD.md'yi yeniden üret / rebuild it
turkrag-bench compare \
  turhistquad__window-2-1__hybrid__zemberek__multilingual-e5-base \
  turhistquad__sentence-300-0__vector__-__multilingual-e5-base   # eşli bootstrap / paired bootstrap
python bench/findings.py                    # FINDINGS.md tablosu / significance table
```

Komutları repo kök klasöründen çalıştır (varsayılan yollar `bench/...`).
*Run from the repository root (default paths are `bench/...`).*

## Klasörler / Layout

```
bench/
├── configs/
│   ├── grid.yaml          # ızgara: veri setleri, chunker'lar, stemmer'lar, retriever'lar
│   └── models/*.yaml      # her embedding modeli = tek YAML / one YAML per model
├── datasets/*.md          # veri kartları (kaynak, lisans, istatistik) / data cards
├── results/*.json         # her ızgara hücresi için bir dosya / one file per grid cell
└── LEADERBOARD.md         # results/ klasöründen üretilir / generated from results/
```

## Ölçülenler / What is measured

| Alan / Field | Açıklama / Description |
|---|---|
| `ndcg@10` | Ana sıralama metriği / primary metric |
| `mrr@10`, `recall@5`, `recall@10` | Belge düzeyinde / document level |
| `index_seconds` | Parçalama + indeks kurma (model yükleme hariç) / chunking + indexing (model load excluded) |
| `query_ms_mean`, `query_ms_p95` | Tek sorgu gecikmesi / single-query latency |

Hibrit hücreler aynı chunker için kurulmuş BM25 ve vektör indekslerini yeniden kullanır; indeks
süreleri ikisinin toplamıdır. *Hybrid cells reuse the BM25 and vector indexes built for the same
chunker; their index time is the sum of both.*

## Katkı / Contributing

- **Model eklemek / Add a model:** [`configs/models/README.md`](configs/models/README.md), tek YAML.
- **Veri seti eklemek / Add a dataset:** `src/turkrag/bench/datasets.py` içinde
  `@register_dataset("ad", info)` ile bir yükleyici yaz, `bench/datasets/<ad>.md` veri kartını ekle
  (lisansı mutlaka kontrol et). *Write a loader with `@register_dataset`, add a data card and
  always check the license.*
- Sonuç dosyalarını ve yeniden üretilmiş `LEADERBOARD.md`'yi PR'a ekle.
  *Include the result files and the regenerated `LEADERBOARD.md` in your PR.*

Sonuçlar donanıma bağlıdır (özellikle süreler); ortam bilgisi her JSON dosyasına yazılır.
*Timings depend on hardware; the environment is recorded in every result file.*
