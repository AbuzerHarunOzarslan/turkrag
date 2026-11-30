# Benchmark (turkrag-bench)

!!! abstract "English"
    This page explains how to run the `turkrag-bench` CLI to evaluate full retrieval pipelines (chunker × stemmer × retriever × embedding model) on the TurHistQuad dataset, lists the metrics, and shows how to add new embedding models via YAML model cards.
    Use `run --dry-run` to preview the selected combinations. It reads the configuration and model cards without loading datasets or models, checking optional stemmers, or writing results.

## Amaç

**TR-MTEB** yalnızca *embedding model*lerini ölçer. **turkrag-bench** ise gerçek bir RAG hattındaki **tüm bileşen kombinasyonlarını** (chunker × stemmer × retriever × model) uçtan uca değerlendirir. Böylece hangi chunk boyutu, hangi stemmer, hangi retriever ve hangi modelin birlikte en iyi sonuç verdiğini görürsünüz.

## CLI Komutları

Komutları repo kök klasöründen çalıştırın (varsayılan yollar `bench/...`).

```bash
# Kayıtlı bileşenleri ve veri setlerini listele
turkrag-bench list

# Seçilen kombinasyonları veri veya model yüklemeden, dosya yazmadan göster
turkrag-bench run --dry-run --chunkers none --stemmers snowball \
  --retrievers bm25,hybrid --models multilingual-e5-small

# Tam grid çalıştır (bench/configs/grid.yaml içindeki kombinasyonlar)
turkrag-bench run

# Hızlı duman testi: sadece ilk 50 sorgu
turkrag-bench run --limit-queries 50

# Belirli modeller ve retrieverlar ile sınırla
turkrag-bench run --models multilingual-e5-small --retrievers bm25,hybrid

# bench/results/*.json dosyalarından LEADERBOARD.md'yi yeniden üret
turkrag-bench leaderboard
```

## İki sonucu karşılaştırmak (anlamlılık)

Her sonuç dosyası soru başına nDCG@10, MRR@10 ve Recall@5 skorlarını (`per_query`) da içerir. `turkrag-bench compare A B`, iki sonucu **eşli bootstrap** ile karşılaştırır: sorular 10.000 kez yerine konarak yeniden örneklenir (sabit tohum). Komut ortalama farkı, %95 güven aralığını ve iki yönlü p değerini yazdırır.

```bash
turkrag-bench compare \
  turhistquad__window-2-1__hybrid__zemberek__multilingual-e5-base \
  turhistquad__sentence-300-0__vector__-__multilingual-e5-base
# --metric mrr@10 · --resamples 10000 · --seed 1 · --json
```

Liderlik tablosundaki güven aralıklarının çakışıp çakışmadığına bakmak, anlamlılık testi yerine geçmez. Çok sayıda karşılaştırma yapıyorsanız p değerlerini düzeltin (`turkrag.bench.stats.holm`). v0.1.0 bulguları: [bench/FINDINGS.md](https://github.com/AbuzerHarunOzarslan/turkrag/blob/main/bench/FINDINGS.md).

## Ölçütler (Metrics)

| Metrik | Açıklama |
|--------|----------|
| **nDCG@10** (birincil) | Normalized Discounted Cumulative Gain @10; pozisyon hassasiyeti olan sıralama kalitesi. |
| **MRR@10** | Mean Reciprocal Rank @10; ilk ilgili belgenin sırasının tersinin ortalaması. |
| **Recall@5** | İlgili belgelerin ilk 5 sonuç içinde bulunma oranı. |
| **Belge düzeyinde değerlendirme** | Bir belgenin sırası, en iyi sıradaki chunk'ının sırasıdır (max-pooling). |
| **İndeks saniyesi** | Parçalama + indeks kurma süresi (model yükleme **hariç**). |
| **Ortalama tek-sorgu gecikmesi** | Sorgu başına arama süresi (ms). |

## Veri Seti: `turhistquad`

- **Kaynak**: [`mteb/TurHistQuadRetrieval`](https://huggingface.co/datasets/mteb/TurHistQuadRetrieval) (MIT lisansı). Veri kartı: `bench/datasets/turhistquad.md`.
- **Belgeler**: 1.213 belge (çoğu Osmanlı tarihi metni, bir kısmı teknoloji raporu).
- **Sorgular**: 1.024 soru.
- **İlgili belgeler**: Her sorguda **2** ilgili belge var — *context passage* (uzun paragraf) ve *short answer string* (kısa cevap).

Python ile hızlı istatistik:

```python
from turkrag.bench.datasets import load_dataset

ds = load_dataset("turhistquad")
print(ds.stats())
# {'n_docs': 1213, 'n_queries': 1024, 'n_qrels': 2048, 'avg_doc_chars': 172.0}
```

## Yeni Embedding Modeli Eklemek (YAML Model Card)

`bench/configs/models/` altına tek bir `.yaml` dosyası koyun; kod yazmanız gerekmez. Anahtarlar (`name` ve `model_id` zorunlu):

```yaml
# bench/configs/models/multilingual-e5-small.yaml
name: "multilingual-e5-small"
model_id: "intfloat/multilingual-e5-small"
query_prefix: "query: "
document_prefix: "passage: "
batch_size: 32
model_kwargs: {}
license: "MIT"
params_millions: 118
notes: "Çok dilli E5 small; Türkçe için güçlü bir başlangıç modeli."
```

Ardından `turkrag-bench run --models multilingual-e5-small` yalnızca bu modelin hücrelerini çalıştırır. Sonuç dosyalarını (`bench/results/*.json`) ve yeniden üretilen `bench/LEADERBOARD.md` dosyasını PR'a ekleyin.

## Liderlik Tablosu

Güncel sonuçlar: <https://github.com/AbuzerHarunOzarslan/turkrag/blob/main/bench/LEADERBOARD.md>

## Örnek: Programatik Grid Çalıştırma

```python
from turkrag.bench.config import load_config

# varsayılan config
cfg = load_config("bench/configs/grid.yaml")

# sadece bm25 + snowball + multilingual-e5-small
cfg2 = cfg.filter(
    retrievers=["bm25"],
    stemmers=["snowball"],
    models=["multilingual-e5-small"],
)
print(cfg2.retrievers, cfg2.stemmers, [m.name for m in cfg2.models])
```

> **Not**: `turkrag-bench` CLI varsayılan olarak `bench/configs/grid.yaml` dosyasını okur; bu dosya `datasets`, `chunkers`, `stemmers`, `retrievers` listelerini ve model kartlarının klasörünü (`models_dir`) tanımlar. Dosya yapısı ve tam alan listesi için `turkrag.bench.config.BenchConfig`, `ChunkerSpec`, `ModelSpec` sınıflarına bakın.
