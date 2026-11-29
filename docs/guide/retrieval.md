# Arama (retrieval)

!!! abstract "English"
    This page covers the three retrievers in TürkRAG: BM25Retriever for lexical search with Turkish stemming, VectorRetriever for dense retrieval with automatic E5/BGE/Nomic prefixes, and HybridRetriever for reciprocal rank fusion. It also explains SearchResult fields, passing Chunk objects with metadata, and batched search via search_many.

## BM25Retriever — Sözcük tabanlı arama

`BM25Retriever` belgeleri ve sorguları aynı hattan geçirir: Türkçe normalizasyon ve `tokenize`, isteğe bağlı stopword çıkarma, ardından kök bulma. Böylece `kitap` sorgusu `kitaplarımızdan` geçen belgeyi bulur. Desteklediği varyantlar: `"okapi"` (varsayılan, Lucene'nin her zaman pozitif IDF'si), `"l"` (BM25L), `"plus"` (BM25+). `stopwords` ile durak kelimeleri dışlayabilirsiniz.

```python
from turkrag.retrieval import BM25Retriever
from turkrag.stem import get_stemmer

# Örnek belge kümesi: kısaltmalar ve uzun ekli kelimeler içerir
documents = [
    "T.C. Başbakanlık Meclisi'nin 2023 yılı faaliyet raporu yayınlandı.",
    "Prof. Dr. Ahmet Yılmaz, Türkiye'nin en uzun nehri Kızılırmak'tır dedi.",
    "Dr. Ayşe Demir, İstanbul Üniversitesi'nde yapay zeka üzerine çalışıyor.",
    "Türkiye Büyük Millet Meclisi (TBMM) yeni kanun tasarısını kabul etti.",
    "Ankara Üniversitesi Fen Fakültesi'nde kimya laboratuvarı açıldı.",
]

# Snowball stemmer ile BM25 (varsayılan okapi varyantı)
retriever = BM25Retriever(
    texts=documents,
    stemmer="snowball",  # "snowball" | "zemberek" | "prefix" | Stemmer örneği
    k1=1.5,
    b=0.75,
    variant="okapi",  # "okapi" | "l" | "plus"
    stopwords=["ve", "veya", "için", "ile", "bu", "o", "bir", "the"],  # isteğe bağlı
)

# Arama
results = retriever.search("Türkiye'nin en uzun nehri hangisidir?", k=3)
for r in results:
    print(f"[{r.score:.4f}] #{r.index}: {r.text[:80]}...")

# İndeks terimlerini görmek için analyze()
terms = retriever.analyze("Türkiye'nin en uzun nehri")
print("Analyze:", terms)
```

**Önemli notlar:**
- `variant="okapi"` Lucene'nin `idf = log(1 + (N - df + 0.5) / (df + 0.5))` formülünü kullanır (her zaman pozitif).
- `stopwords` normal (köklenmemiş) biçimde verilir; küçük harfe çevrilip kök bulmadan **önce** çıkarılır.
- Hiç ortak terimi olmayan (skoru 0 olan) belgeler sonuçlara eklenmez; bu yüzden `k`'dan az sonuç dönebilir.
- `get_scores(query)` tüm belgeler için ham BM25 skorlarını `np.ndarray` olarak döndürür.

## VectorRetriever — Yoğun vektör arama

`VectorRetriever` bellek içi kosinüs benzerliği ile tam (exact) arama yapar. `embedding_model` olarak bir model adı (ör. `"intfloat/multilingual-e5-small"`) veya `Embedder` protokolünü uygulayan bir nesne alır. Bilinen modeller için `known_prefixes` ile `query_prefix` / `document_prefix` otomatik eklenir.

```python
from turkrag.retrieval import VectorRetriever, known_prefixes, get_embedder
from turkrag.chunking import SentenceChunker

# Bilinen prefix'leri kontrol etme
print("E5 prefixleri:", known_prefixes("intfloat/multilingual-e5-small"))
# ('query: ', 'passage: ')

# Belgeleri chunk'lara bölme (metadatas ile birlikte)
chunker = SentenceChunker(max_chars=500, overlap_sentences=1)
metin = (
    "T.C. Devlet Meteoroloji Genel Müdürlüğü hava durumu tahminlerini açıkladı. "
    "Prof. Dr. Mehmet Öz, İstanbul Tıp Fakültesi'nden kardiyoloji uzmanıdır. "
    "Türkiye'nin en uzun nehri Kızılırmak'tır, uzunluğu yaklaşık 1355 km'dir."
)
chunks = chunker.chunk(metin)

# VectorRetriever oluşturma (otomatik prefix ile)
vr = VectorRetriever(
    chunks,  # Chunk nesneleri doğrudan verilebilir; start/end metadata'ya eklenir
    embedding_model="intfloat/multilingual-e5-small",  # model adı yeterli
    # ek ayarlar: batch_size=32, device="cpu", query_prefix=..., model_kwargs={...}
)

# Arama
results = vr.search("Kızılırmak nehrinin uzunluğu kaç km?", k=2)
for r in results:
    print(f"[{r.score:.4f}] #{r.index}: {r.text}")
    print(f"  metadata: {r.metadata}")
```

### Özel Embedder protokolü

Kendi embedding modelinizi (bir API, ONNX, ince ayarlı bir model…) kullanmak için `embed_documents` ve `embed_query` metodlarını yazmanız yeterli; `Embedder`'dan kalıtım zorunlu değildir:

```python
import numpy as np
from turkrag.retrieval import Embedder, VectorRetriever  # Embedder: tip ipucu/isinstance için
from typing import Sequence


class MyEmbedder:  # Embedder protokolünü uygular
    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        # (len(texts), dim) float32 döndürmelidir
        return np.random.rand(len(texts), self.dim).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        # (dim,) float32 döndürmelidir
        return np.random.rand(self.dim).astype(np.float32)


custom_vr = VectorRetriever(
    texts=["Örnek belge bir", "Örnek belge iki"], embedding_model=MyEmbedder(dim=128)
)
print(custom_vr.search("test", k=1)[0].score)
```

## HybridRetriever — Karma sıralama (RRF)

`HybridRetriever` birden fazla retriever'ı **Reciprocal Rank Fusion (RRF)** ile birleştirir:

```
score(d) = Σ w_i / (k + rank_i(d))
```

- `rrf_k=60` (varsayılan)
- `candidate_k=50` (her retriever'dan alınacak aday sayısı)
- `weights` ile retriever başına ağırlık (varsayılan eşit)

```python
from turkrag.retrieval import BM25Retriever, VectorRetriever, HybridRetriever
from turkrag.chunking import SentenceChunker

# Belgeler
docs = [
    "T.C. Başbakanlık 2024 bütçesi Meclis'te onaylandı.",
    "Prof. Dr. Ali Veli, Türkiye'nin en uzun nehri Kızılırmak'tır açıkladı.",
    "Dr. Fatma Şahin, Ankara Üniversitesi'nden biyoloji ödevini verdi.",
    "İstanbul Teknik Üniversitesi'nde yapay zeka konferansı düzenlendi.",
    "Türkiye Cumhuriyeti Merkez Bankası faiz kararı açıkladı.",
]

# 1) BM25 retriever
bm25 = BM25Retriever(texts=docs, stemmer="snowball", variant="okapi")

# 2) Vector retriever
vr = VectorRetriever(texts=docs, embedding_model="intfloat/multilingual-e5-small")

# 3) HybridRetriever (ağırlıklı RRF)
hybrid = HybridRetriever(
    retrievers=[bm25, vr],
    weights=[0.6, 0.4],  # BM25 %60, Vector %40
    rrf_k=60,
    candidate_k=50,
)

# Arama
results = hybrid.search("Türkiye'nin en uzun nehri nedir?", k=3)
for r in results:
    print(f"[{r.score:.4f}] #{r.index}: {r.text[:70]}...")

# search_many ile toplu sorgu
queries = [
    "Türkiye'nin en uzun nehri?",
    "Başbakanlık bütçesi ne zaman?",
    "Yapay zeka konferansı nerede?",
]
batch_results = hybrid.search_many(queries, k=2)
for i, q_results in enumerate(batch_results):
    print(f"\nSorgu {i + 1}: {queries[i]}")
    for r in q_results:
        print(f"  [{r.score:.4f}] #{r.index}: {r.text[:60]}...")
```

### `HybridRetriever.from_texts` kısayolu

Tek seferde BM25 + Vector + Hybrid kurmak için:

```python
from turkrag.retrieval import HybridRetriever

hybrid = HybridRetriever.from_texts(
    texts=docs,
    embedding_model="intfloat/multilingual-e5-small",
    stemmer="snowball",
    weights=[0.5, 0.5],
    rrf_k=60,
    candidate_k=50,
)
print(hybrid.search("Kızılırmak nehri", k=2)[0].text)
```

## SearchResult alanları

Her arama sonucu bir `SearchResult` nesnesidir:

| Alan | Tür | Açıklama |
|------|-----|----------|
| `text` | `str` | Belge/chunk metni |
| `score` | `float` | Retriever'a özgü skor: BM25 skoru, kosinüs benzerliği ya da RRF skoru. Farklı retriever'ların skorları karşılaştırılamaz; sıralama için kullanın. |
| `index` | `int` | Orijinal `texts` dizisindeki indeks |
| `metadata` | `dict[str, Any]` | İndekslerken verilen `metadatas` + `Chunk` girdilerinde `chunker`, `n_sentences`, `start`, `end` |

```python
from turkrag.retrieval import SearchResult

# SearchResult doğrudan da oluşturulabilir (test/mock için)
sr = SearchResult(text="Örnek metin", score=0.87, index=5, metadata={"source": "wiki", "page": 12})
print(sr.text, sr.score, sr.index, sr.metadata)
```

## Chunk nesneleri ve metadatalar ile çalışma

`Chunker.chunk()` `Chunk` nesneleri döndürür; bunları doğrudan retriever'a verebilirsiniz. Her sonucun metadata'sında chunk'ın kaynak metindeki `start`/`end` ofsetleri bulunur.

```python
from turkrag.chunking import SentenceChunker
from turkrag.retrieval import VectorRetriever

metin = (
    "T.C. Milli Eğitim Bakanlığı yeni müfredatı açıkladı. "
    "Prof. Dr. Ahmet Hoca, ders kitaplarında değişiklik yapıldığını belirtti. "
    "Öğrenciler 2024-2025 eğitim-öğretim yılından itibaren yeni programla başlayacak."
)

chunks = SentenceChunker(max_chars=120, overlap_sentences=1).chunk(metin)

# Kendi alanlarınızı metadatas ile ekleyin; chunk bilgileriyle birleştirilir.
metadatas = [{"doc_id": "belge_001", "chunk_id": c.index} for c in chunks]

vr = VectorRetriever(chunks, metadatas=metadatas, embedding_model="intfloat/multilingual-e5-small")

for r in vr.search("Milli Eğitim Bakanlığı müfredat", k=2):
    print(f"Skor: {r.score:.4f}, chunk: {r.index}")
    print(f"  Metin: {r.text}")
    print(f"  Metadata: {r.metadata}")  # chunker, n_sentences, start, end, doc_id, chunk_id
```

## search_many — Toplu sorgu

Tüm retriever'lar `search_many(queries, k)` metodunu sağlar. `VectorRetriever` ve `HybridRetriever` içte batch embedding yaparak hız kazandırır.

```python
from turkrag.retrieval import BM25Retriever, VectorRetriever, HybridRetriever

docs = [
    "Ankara Türkiye'nin başkentidir.",
    "İstanbul Türkiye'nin en kalabalık şehridir.",
    "İzmir Ege bölgesinin incisidir.",
    "Trabzon Karadeniz'in mucizesidir.",
]

bm25 = BM25Retriever(texts=docs, stemmer="snowball")
vr = VectorRetriever(texts=docs, embedding_model="intfloat/multilingual-e5-small")
hybrid = HybridRetriever(retrievers=[bm25, vr], weights=[0.5, 0.5])

queries = [
    "Türkiye'nin başkenti neresidir?",
    "En kalabalık şehir hangisidir?",
    "Karadeniz bölgesinde hangi şehir meşhurdur?",
]

# Her retriever için batch arama
bm25_batch = bm25.search_many(queries, k=2)
vr_batch = vr.search_many(queries, k=2)
hybrid_batch = hybrid.search_many(queries, k=2)

for i, q in enumerate(queries):
    print(f"\nSorgu: {q}")
    print(f"  BM25:    {[(r.index, f'{r.score:.3f}') for r in bm25_batch[i]]}")
    print(f"  Vector:  {[(r.index, f'{r.score:.3f}') for r in vr_batch[i]]}")
    print(f"  Hybrid:  {[(r.index, f'{r.score:.3f}') for r in hybrid_batch[i]]}")
```

## Özet: Hangi retriever ne zaman?

| Retriever | Kullanım senaryosu |
|-----------|-------------------|
| `BM25Retriever` | Anahtar kelime/terim eşleşmesi kritikse, düşük kaynaklı ortamlarda, Türkçe köklerle çalışır. |
| `VectorRetriever` | Anlamsal benzerlik, eş anlamlılar, çok dilli sorgularda; GPU/CPU belleği yeterliyse. |
| `HybridRetriever` | Hem sözcük hem anlam yakalamak istiyorsanız; RRF ile sıralama birleştirme. |
