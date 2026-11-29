# Kök bulma (stemming)

!!! abstract "English"
    Turkish is an agglutinative language where words carry many suffixes (e.g., "kitaplarımızdan" → "kitap"). This page explains why stemming is essential for Turkish retrieval, compares the built-in stemmers (Snowball, Prefix, Zemberek, none), and shows how to use `get_stemmer`, `Stemmer.analyze`, and create custom stemmers with `@register_stemmer`.

Türkçe, eklerin yoğun kullanıldığı bir **eklemeli (agglutinative)** dildir. "kitaplarımızdan", "evlerimizdeki", "çalışmalarınızdan" gibi tek kelimeler aslında kök + birden fazla ek birleşimidir. Arama ve RAG hatırlama (retrieval) sistemlerinde bu kelimeleri köklerine indirgemek (stemming), "kitap" arayan kullanıcının "kitaplarımızdan" içeren belgeleri bulmasını sağlar.

## Neden Türkçe'de kök bulma kritik?

| Örnek kelime | Kök | Açıklama |
|--------------|-----|----------|
| `kitaplarımızdan` | `kitap` | Çoğul + sahiplik + ayrılma ekleri |
| `evlerimizdeki` | `ev` | Çoğul + sahiplik + yer ekleri |
| `çalışmalarınızdan` | `çalışma` | Fiil kök + isim ek + çoğul + sahiplik + ayrılma |

Kök bulma olmadan BM25 gibi sözcük tabanlı aramalar bu biçimleri **farklı terimler** olarak görür ve hatırlama (recall) düşer. (Vektör arama kök bulma kullanmaz; stemmer'lar BM25 tarafını ve hibrit aramayı etkiler.)

## Yerleşik stemmer'lar

TürkRAG dört yerleşik stemmer sunar. Kısa isimleri `get_stemmer()` ile ve `stemmer="..."` parametresi alan her yerde kullanılabilir.

| Kısa isim | Sınıf | Varsayılan ayar | Avantajlar | Dezavantajlar |
|-----------|-------|-----------------|------------|---------------|
| `"snowball"` | `SnowballStemmer` | `cache_size=100000` | Hızlı, bağımsız, PyPI paketi (`snowballstemmer`) | Bazen aşırı kırpar (örn. `türkiye` → `türki`) |
| `"prefix"` | `PrefixStemmer` | `length=5` (F5) | Çok hızlı, bağımlılık yok, deterministik | Dil bilgisi bilmez, yanlış kırpabilir |
| `"zemberek"` | `ZemberekStemmer` | `mode="lemma"`, `cache_size=200000` | Sözlük tabanlı morfolojik analizle doğru lemma (örn. `nehri` → `nehir`, `kitabı` → `kitap`) | İsteğe bağlı `zemberek-python` paketi gerekir; ilk yükleme ~5 sn, indeksleme daha yavaş |
| `"none"` | `IdentityStemmer` | — | Kök bulma yok, karşılaştırma için temel çizgi (baseline) | Çekimli biçimler eşleşmez |

> **Not:** `ZemberekStemmer`, Zemberek'in saf Python sürümü olan `zemberek-python` paketini kullanır (Java gerekmez). Kurulum: `pip install "turkrag[zemberek]"`.

## Hızlı başlangıç

```python
from turkrag.stem import get_stemmer

# Varsayılan (Snowball)
stemmer = get_stemmer("snowball")
print(stemmer.analyze("Kitaplarımızdan birini okudum."))
# ['kitap', 'bir', 'okudu']

# Prefix (F5)
stemmer = get_stemmer("prefix", length=5)
print(stemmer("kitaplarımızdan"))  # 'kitap'

# Zemberek (lemma modu)
stemmer = get_stemmer("zemberek", mode="lemma")
print(stemmer("nehri"))  # 'nehir'
print(stemmer("kitabı"))  # 'kitap'

# Hiç kök bulma (baseline)
stemmer = get_stemmer("none")
print(stemmer.analyze("Kitaplarımızdan birini okudum."))
# ['kitaplarımızdan', 'birini', 'okudum']
```

## `Stemmer.analyze` — metni tokenize edip köklerine indirger

`Stemmer` taban sınıfı `analyze(text)` metodu sunar; içinde `turkrag.text.tokenize` kullanılır (küçük harfe çevirir, şapka seslerini kaldırır, apostroflu ekleri ayırır).

```python
from turkrag.stem import get_stemmer

stemmer = get_stemmer("snowball")
tokens = stemmer.analyze("Türkiye'nin en uzun nehri Kızılırmak'tır.")
print(tokens)
# ['türki', 'en', 'uz', 'nehri', 'kızılırmak']  (Snowball kural tabanlıdır; köklerin her zaman gerçek kelime olması gerekmez)
```

> `tokenize` davranışı: `lowercase=True`, `strip_circumflex=True`, `keep_apostrophe_suffix=False` (varsayılanlar).

## Kendi stemmer'ınızı yazmak

1. `Stemmer` alt sınıfı oluşturun.
2. `stem(word: str) -> str` metodunu uygulayın.
3. Sınıfı `@register_stemmer("adınız")` ile kaydedin.

Kayıt sonrası `get_stemmer("adınız")`, `BM25Retriever(..., stemmer="adınız")` ve `HybridRetriever.from_texts(..., stemmer="adınız")` çalışır. `tests/stem/test_contract.py` içindeki ortak sözleşme testleri kayıtlı her stemmer'da otomatik çalışır.

```python
from turkrag.stem import Stemmer, register_stemmer


@register_stemmer("custom_truncate3")
class Truncate3Stemmer(Stemmer):
    """İlk 3 harfi kök olarak alır (örnek amaçlı)."""

    def stem(self, word: str) -> str:
        return word[:3]


# Artık isimle erişilebilir
from turkrag.stem import get_stemmer

stemmer = get_stemmer("custom_truncate3")
print(stemmer.analyze("Kitaplarımızdan birini okudum."))
# ['kit', 'bir', 'oku']
```

### Sözleşme (contract) hatırlatmaları

- `stem(word)` **tek bir kelime** alır, **küçük harfli** kök döndürür.
- `analyze(text)` ve `stem_tokens(tokens)` taban sınıfta zaten vardır; override etmeniz gerekmez.
- Sonuçlar örnek başına önbelleğe alınır (`cache_size`, varsayılan 100.000 kelime). Kendi `__init__` metodunuzu yazarsanız `super().__init__(cache_size=...)` çağırmayı unutmayın.
- Boş kök dönerse kelimenin kendisi kullanılır.

## Retrieval pipelines ile kullanım

`HybridRetriever.from_texts` ve `BM25Retriever` `stemmer=` parametresini kabul eder (isim, instance veya `None`).

```python
from turkrag.retrieval import HybridRetriever
from turkrag.chunking import SentenceChunker

metin = """
Prof. Dr. Ali Bey, Türkiye'nin en uzun nehrinin Kızılırmak olduğunu anlattı.
T.C. tarihindeki en büyük barajlardan biri Keban Barajı'dır.
"""

chunks = SentenceChunker(max_chars=800, overlap_sentences=1).split(metin)

# Snowball (varsayılan)
retriever = HybridRetriever.from_texts(
    chunks,
    embedding_model="intfloat/multilingual-e5-small",
    stemmer="snowball",
)
print(retriever.search("Türkiye'nin en uzun nehri hangisidir?", k=2))

# Zemberek ile
retriever_z = HybridRetriever.from_texts(
    chunks,
    embedding_model="intfloat/multilingual-e5-small",
    stemmer="zemberek",
)
print(retriever_z.search("Türkiye'nin en uzun nehri hangisidir?", k=2))
```

## Özet: hangi stemmer ne zaman?

| Senaryo | Öneri |
|---------|-------|
| Hızlı, ek bağımlılık yok | `"snowball"` (varsayılan) |
| En hızlı, basit bir baseline | `"prefix"` (length=5) |
| Daha doğru kökler, indeksleme süresi önemli değil | `"zemberek"` (mode="lemma") |
| Kök bulmanın etkisini ölçmek için kontrol | `"none"` |

---

**İlgili sayfalar**
- [Metin işleme](text.md) — `lower_tr`, `normalize`, `tokenize`, `SentenceSplitter`
- [Chunking](chunking.md) — `SentenceChunker`, `ParagraphChunker`, `WindowChunker`
- [Retrieval](retrieval.md) — `BM25Retriever`, `VectorRetriever`, `HybridRetriever`

Hangi stemmer'ın sizin verinizde daha iyi olduğunu görmek için [benchmark](benchmark.md) sonuçlarına bakın.
