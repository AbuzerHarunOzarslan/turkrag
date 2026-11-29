# Hızlı Başlangıç

!!! abstract "English"
    Quick installation guide and minimal working examples for TürkRAG. Shows the three-line target API (chunk → hybrid retrieve → search) and a BM25-only fallback that requires no model download.

## Kurulum

TürkRAG, ihtiyacınız olan bileşenlere göre kurulum ekstraları sunar:

| Ekstra | Paketler | Açıklama |
|--------|----------|----------|
| `turkrag` | `snowballstemmer`, `rank-bm25`, `numpy` | Metin, chunking, stem, BM25 (çekirdek) |
| `turkrag[vector]` | `sentence-transformers` | Yoğun vektör arama (VectorRetriever) |
| `turkrag[zemberek]` | `zemberek-python` | Zemberek kök bulucu |
| `turkrag[langchain]` | `langchain-core`, `langchain-text-splitters` | LangChain entegrasyonu |
| `turkrag[llamaindex]` | `llama-index-core` | LlamaIndex entegrasyonu |
| `turkrag[bench]` | `turkrag[vector]`, `huggingface-hub`, `pyarrow`, `pyyaml` | Benchmark aracı (`turkrag-bench`) |
| `turkrag[all]` | yukarıdaki hepsi | Tüm özellikler |

```bash
# Sadece çekirdek (BM25 + chunking + stem)
pip install turkrag

# Vektör arama ile birlikte
pip install "turkrag[vector]"

# Her şey
pip install "turkrag[all]"
```

## 3 Satırda Hedef API

En yaygın kullanım: cümle tabanlı chunking → hibrit arama (BM25 + vektör) → sorgu.

```python
from turkrag.chunking import SentenceChunker
from turkrag.retrieval import HybridRetriever

# 1. Metni cümlelerine ayırıp chunk'lara böl
metin = (
    "T.C. Başbakanlık Meclisi Dr. Ahmet Yılmaz'ın katıldığı toplantıda "
    "kapsamlı bir değerlendirme yapıldı. Prof. Dr. Ayşe Demir, Türkiye'nin "
    "en uzun nehri Kızılırmak'tır dedi. Bu bilgi coğrafya ders kitabında da "
    "geçiyor. 2024 yılında yapılan araştırmalar bunu onaylıyor."
)
chunks = SentenceChunker(max_chars=800, overlap_sentences=1).split(metin)

# 2. Hibrit retriever oluştur (BM25 + vektör)
retriever = HybridRetriever.from_texts(
    chunks, embedding_model="intfloat/multilingual-e5-small", stemmer="snowball"
)

# 3. Sorgu yap
sonuclar = retriever.search("Türkiye'nin en uzun nehri hangisidir?", k=3)
for r in sonuclar:
    print(f"[skor={r.score:.3f}] {r.text[:80]}...")
```

## Model İndirmeye Gerek Kalmadan: Sadece BM25

Vektör modeli indirmek istemiyorsanız `BM25Retriever` tek başına çalışır.

```python
from turkrag.chunking import SentenceChunker
from turkrag.retrieval import BM25Retriever

metin = (
    "T.C. Maliye Bakanlığı'ndan Dr. Mehmet Öz, yeni vergi kanunu tasarısı "
    "hakkında açıklama yaptı. Prof. Dr. Fatma Kara, kanunun şirketlerin "
    "nakit akışlarını olumlu etkileyeceğini belirtti. TÜİK verilerine göre "
    "2023 yılında vergi gelirleri rekor seviyeye ulaştı."
)
chunks = SentenceChunker(max_chars=800, overlap_sentences=1).split(metin)

retriever = BM25Retriever(chunks, stemmer="snowball")
sonuclar = retriever.search("vergi kanunu şirketler nakit akışı", k=3)
for r in sonuclar:
    print(f"[skor={r.score:.3f}] {r.text[:80]}...")
```

## Sonraki Adımlar

- [Örnek notebook](https://github.com/AbuzerHarunOzarslan/turkrag/blob/main/examples/quickstart.ipynb) — tüm parçalar tek yerde, TurHistQuAD üzerinde küçük bir ölçümle
- [Parçalama (chunking)](guide/chunking.md) — `SentenceChunker`, `ParagraphChunker`, `WindowChunker` ve özel chunker yazımı
- [Kök bulma](guide/stemming.md) — Snowball, Zemberek, Prefix ve Identity stemmer
- [Arama](guide/retrieval.md) — BM25, vektör arama, RRF ile hibrit arama
- [LangChain ve LlamaIndex](guide/langchain.md) — `TurkishTextSplitter`, `TurkRAGRetriever`, `TurkishNodeParser`
- [Benchmark](guide/benchmark.md) — Veri seti, metrikler, model YAML'ları
- [Metin işleme](guide/text.md) — `lower_tr`, `upper_tr`, `normalize`, `tokenize`, `split_sentences`
