# TürkRAG

Türkçe RAG sistemleri için arama kalitesi katmanı ve uçtan uca benchmark.

!!! abstract "English"
    TürkRAG adds a Turkish-aware retrieval layer to LangChain and LlamaIndex pipelines:
    sentence-safe chunking with a Turkish abbreviation dictionary, stem-aware BM25,
    dense and hybrid (RRF) search, and an end-to-end benchmark (`turkrag-bench`).

```bash
pip install turkrag            # metin, chunking, kök bulma, BM25
pip install "turkrag[vector]"  # + vektör ve hibrit arama
```

```python
from turkrag.chunking import SentenceChunker
from turkrag.retrieval import HybridRetriever

chunks = SentenceChunker(max_chars=800, overlap_sentences=1).split(metin)
retriever = HybridRetriever.from_texts(
    chunks, embedding_model="intfloat/multilingual-e5-small", stemmer="snowball"
)
sonuclar = retriever.search("Türkiye'nin en uzun nehri hangisidir?", k=5)
```

## Neden?

- **Kısaltmalar cümleyi bölmez.** `Dr.`, `Prof.`, `T.C.`, `1. Dünya Savaşı` gibi yapılarda
  genel amaçlı bölücüler cümleyi ortadan keser; TürkRAG'ın chunker'ları asla cümle kesmez.
- **Ekler aramayı bozmaz.** `kitaplarımızdan` sorgusu `kitap` geçen belgeyi bulur
  (Snowball varsayılan, Zemberek isteğe bağlı).
- **Türkçe büyük/küçük harf doğru.** `I → ı`, `İ → i`.
- **Ölçülebilir.** `turkrag-bench`, chunker × stemmer × retriever × model kombinasyonlarını
  Türkçe bir veri setinde ölçer ve [liderlik tablosu](https://github.com/AbuzerHarunOzarslan/turkrag/blob/main/bench/LEADERBOARD.md) üretir.

## Nereden başlamalı?

- [Hızlı başlangıç](quickstart.md)
- [Kılavuz: metin işleme](guide/text.md), [parçalama](guide/chunking.md),
  [kök bulma](guide/stemming.md), [arama](guide/retrieval.md),
  [LangChain ve LlamaIndex](guide/langchain.md), [benchmark](guide/benchmark.md)
- Katkı vermek mi istiyorsunuz? [İlk katkı için uygun işler](good-first-issues.md)
