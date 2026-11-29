# Parçalama (Chunking)

!!! abstract "English"
    This page explains TürkRAG's three built-in chunkers (Sentence, Paragraph, Window), the `Chunk` data structure with exact character offsets, how to create chunkers by name, and how to implement a custom chunker by subclassing `Chunker` and registering it.

TürkRAG, Türkçe metinlerde cümle sınırlarını asla kesmeyen üç yerleşik parçalayıcı (chunker) sunar. Tüm chunker'lar `Chunker` temel sınıfından türetilir ve `Chunk` nesneleri döndürür; her `Chunk`, orijinal metindeki **tam karakter ofsetlerini** (`start`, `end`) taşır — yani `source[chunk.start:chunk.end] == chunk.text` her zaman doğrudur.

`max_chars` parametresi **yumuşak bir sınırdır**: tek bir cümle `max_chars`'tan uzunsa, o cümle **bölünmez**, chunk o cümleyi içerecek şekilde büyür.

---

## Yerleşik Chunker'lar

### 1. `SentenceChunker`

Ardışık cümleleri `max_chars` limitine kadar paketler. `overlap_sentences` ile önceki chunk'tan kaç cümle tekrar edileceğini ayarlarsınız.

```python
from turkrag.chunking import SentenceChunker

metin = (
    "T.C. Dışişleri Bakanlığı'nın resmi açıklamasına göre, "
    "Dr. Ayşe Yılmaz 15 Ağustos 2024'te Brüksel'de toplantıya katıldı. "
    "Prof. Dr. Mehmet Öztürk de aynı gün Ankara'da bir seminer verdi. "
    "Bu gelişmeler diplomatik ilişkilerimiz için çok önemlidir."
)

chunker = SentenceChunker(max_chars=120, overlap_sentences=1)
chunks = chunker.chunk(metin)

for i, ch in enumerate(chunks):
    print(f"Chunk {i}: start={ch.start}, end={ch.end}, text={ch.text!r}")
    # Doğrulama: orijinal metin dilimleme ile chunk.text aynı olmalı
    assert metin[ch.start : ch.end] == ch.text
```

### 2. `ParagraphChunker`

Tam paragrafları (boş satırla ayrılmış blokları) `max_chars` limitine kadar paketler. Sığdıkça ardışık paragraflar birleştirilir. Tek başına `max_chars`'tan uzun bir paragraf yeni bir chunk'ta başlar ve **cümle aralarından** bölünür; cümlenin ortası asla kesilmez.

```python
from turkrag.chunking import ParagraphChunker

metin = (
    "Birinci paragraf. T.C. kimlik numarası 12345678901 olan kişi.\n\n"
    "İkinci paragraf. Dr. Ahmet Bey'in çalışmaları üzerine uzun bir analiz. "
    "Bu paragraf kasıtlı olarak max_chars limitini aşıyor ki davranışı görelim. "
    "Kelimeler kelimeler eklenerek paragraf uzatılıyor. "
    "Son cümle bu paragrafın sonu."
)

chunker = ParagraphChunker(max_chars=100, overlap_sentences=0)
chunks = chunker.chunk(metin)

for i, ch in enumerate(chunks):
    print(f"Chunk {i}: len={len(ch.text)}, start={ch.start}, end={ch.end}")
    assert metin[ch.start : ch.end] == ch.text
```

### 3. `WindowChunker`

Sabit boyutlu bir **cümle penceresi** (`window_sentences`) ile metin üzerinde kayar. `overlap_sentences`, ardışık iki pencerenin kaç cümleyi paylaşacağını belirler (`window_sentences`'tan küçük olmalı). İsteğe bağlı `max_chars` verilirse, sığmayan pencere sondan cümle atılarak kısaltılır (en az bir cümle kalır).

```python
from turkrag.chunking import WindowChunker

metin = "Cümle bir. Cümle iki. Cümle üç. Cümle dört. Cümle beş. Cümle altı."

chunker = WindowChunker(window_sentences=3, overlap_sentences=1, max_chars=200)
chunks = chunker.chunk(metin)

for i, ch in enumerate(chunks):
    print(f"Window {i}: {ch.metadata['n_sentences']} cümle, text={ch.text!r}")
    assert metin[ch.start : ch.end] == ch.text
```

---

## `Chunk` Yapısı ve Alanları

`Chunk` sınıfı şu alanları taşır (tüm chunker'lar bu sınıfı döndürür):

| Alan | Tür | Açıklama |
|------|-----|----------|
| `text` | `str` | Chunk metni (orijinal metnin `start:end` dilimi). |
| `start` | `int` | Orijinal metinde chunk'ın başlangıç karakter ofseti (dahil). |
| `end` | `int` | Orijinal metinde chunk'ın bitiş karakter ofseti (hariç). |
| `index` | `int` | Belge içindeki chunk sırası (0-tabanlı). |
| `metadata` | `dict[str, Any]` | Ek bilgi: `{"chunker": "sentence", "n_sentences": 2}`. |

**Garanti:** `source[chunk.start:chunk.end] == chunk.text` her zaman geçerlidir.

```python
from turkrag.chunking import SentenceChunker, Chunk

metin = "Merhaba dünya. Bu bir test cümlesidir."
chunker = SentenceChunker(max_chars=50)
chunks = chunker.chunk(metin)

ch: Chunk = chunks[0]
print(f"text: {ch.text!r}")
print(f"start: {ch.start}, end: {ch.end}")
print(f"index: {ch.index}")
print(f"metadata: {ch.metadata}")
print(f"offset doğrulaması: {metin[ch.start : ch.end] == ch.text}")
```

---

## İsme Göre Chunker Oluşturma: `get_chunker`

`get_chunker(name, **kwargs)` ile kayıtlı chunker'ları isme göre örneklendirebilirsiniz. Kayıtlı isimler: `"sentence"`, `"paragraph"`, `"window"`.

```python
from turkrag.chunking import get_chunker

# SentenceChunker
chunker1 = get_chunker("sentence", max_chars=600, overlap_sentences=1)
print(type(chunker1).__name__)

# ParagraphChunker
chunker2 = get_chunker("paragraph", max_chars=1200, overlap_sentences=0)
print(type(chunker2).__name__)

# WindowChunker
chunker3 = get_chunker("window", window_sentences=4, overlap_sentences=2, max_chars=800)
print(type(chunker3).__name__)
```

---

## Chunker Karşılaştırma Tablosu

| Özellik | `SentenceChunker` | `ParagraphChunker` | `WindowChunker` |
|---------|-------------------|---------------------|-----------------|
| **Temel birim** | Cümle | Paragraf (boş satırla ayrılmış blok) | Sabit cümle penceresi |
| **Paketleme stratejisi** | Ardışık cümleleri `max_chars`'a kadar toplayarak | Tam paragrafları `max_chars`'a kadar toplayarak | `window_sentences` boyutunda kayan pencere |
| **Örtüşme (overlap)** | `overlap_sentences`: önceki chunk'ın son cümleleri (sığarsa) | `overlap_sentences`: önceki chunk'ın son cümleleri (sığarsa) | `overlap_sentences`: ardışık pencerelerin paylaştığı cümle sayısı |
| **Uzun içerik** | Tek cümle `max_chars`'ı aşarsa kendi başına bir chunk olur | Uzun paragraf cümle aralarından bölünür | `max_chars` verilirse pencere kısaltılır (en az bir cümle) |
| **Tipik kullanım** | Genel amaçlı RAG, cümle bazlı arama | Paragraf yapısı anlamlı belgeler: raporlar, makaleler | Yerel bağlam penceresi, sliding-window retrieval |
| **Varsayılan `max_chars`** | 800 | 1500 | `None` (sınırsız) |
| **Metadata** | `{"chunker": "sentence", "n_sentences": …}` | `{"chunker": "paragraph", "n_sentences": …}` | `{"chunker": "window", "n_sentences": …}` |

---

## Kendi Chunker'ınızı Yazma

Yeni bir chunker eklemek için:

1. `Chunker` sınıfını alt sınıflayın.
2. `chunk(self, text: str) -> list[Chunk]` metodunu uygulayın. Cümle aralıkları için `self.splitter.spans(text)`, `Chunk` nesnelerini üretmek için `self._make_chunks(text, gruplar, isim)` yardımcılarını kullanın; böylece cümle garantisi korunur.
3. Sınıfı `@register_chunker("isim")` dekoratörüyle kaydedin ve `tests/chunking/test_chunkers.py` içindeki `CONFIGS` listesine bir örneğini ekleyin; ortak sözleşme testleri otomatik çalışır.

Örnek: sıkça sorulan sorular (SSS) metinlerinde **her soru cümlesinde yeni bir chunk başlatan** bir chunker.

```python
from turkrag.chunking import Chunk, Chunker, get_chunker, register_chunker


@register_chunker("soru")
class QuestionChunker(Chunker):
    """Her soru cümlesinde yeni bir chunk başlatır (SSS metinleri için)."""

    def chunk(self, text: str) -> list[Chunk]:
        groups: list[list[tuple[int, int]]] = [[]]
        for start, end in self.splitter.spans(text):
            if text[start:end].endswith("?") and groups[-1]:
                groups.append([])
            groups[-1].append((start, end))
        return self._make_chunks(text, [g for g in groups if g], "soru")


metin = (
    "Kargo ne zaman gelir? Siparişler 2 iş gününde kargoya verilir. "
    "İade var mı? Evet, ürünler 14 gün içinde iade edilebilir."
)
for parca in get_chunker("soru").split(metin):
    print(parca)
# Kargo ne zaman gelir? Siparişler 2 iş gününde kargoya verilir.
# İade var mı? Evet, ürünler 14 gün içinde iade edilebilir.
```

> **İpucu:** `Chunker.__init__` bir `splitter` parametresi alır (varsayılan: Türkçe kısaltma sözlüklü `SentenceSplitter()`); alana özel kısaltmalar için `SentenceSplitter(extra_abbreviations=[...])` verebilirsiniz.

---

## Özet

- **Garanti:** Hiçbir chunker cümle kesmez; `max_chars` yumuşak sınırdır.
- **Üç yerleşik chunker:** `SentenceChunker`, `ParagraphChunker`, `WindowChunker`.
- **`Chunk` ofsetleri:** `source[chunk.start:chunk.end] == chunk.text` her zaman doğrudur.
- **Fabrika fonksiyonu:** `get_chunker("sentence" | "paragraph" | "window", **kwargs)`.
- **Yeni chunker:** `Chunker` alt sınıfı + `chunk` implementasyonu + `@register_chunker("isim")`.
