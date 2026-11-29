# TürkRAG

[![CI](https://github.com/AbuzerHarunOzarslan/turkrag/actions/workflows/ci.yml/badge.svg)](https://github.com/AbuzerHarunOzarslan/turkrag/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/turkrag.svg)](https://pypi.org/project/turkrag/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
<!-- ALL-CONTRIBUTORS-BADGE:START - Do not remove or modify this section -->
[![All Contributors](https://img.shields.io/badge/all_contributors-1-orange.svg?style=flat-square)](#katkıcılar--contributors)
<!-- ALL-CONTRIBUTORS-BADGE:END -->

**Türkçe RAG sistemleri için arama kalitesi katmanı ve uçtan uca benchmark.**
*A Turkish-aware retrieval layer and end-to-end benchmark for RAG systems.*

[Türkçe](#türkçe) · [English](#english)

---

## Türkçe

TürkRAG; LangChain ve LlamaIndex'in **yerini almaz**, onların üzerine eklenen Türkçe'ye özel bir katmandır.

| Sorun | TürkRAG çözümü |
|---|---|
| Genel bölücüler `Dr.`, `vb.`, `T.C.` gibi kısaltmalarda cümleyi yanlış keser | Türkçe kısaltma sözlüklü cümle bölücü, cümle sınırını asla bölmeyen chunker'lar |
| BM25 `kitaplarımızdan` ile `kitap`ı eşleştiremez | Kök tabanlı BM25 (Snowball, isteğe bağlı Zemberek) |
| `I`/`ı`, `İ`/`i` dönüşümü ve şapkalı harfler eşleşmeyi bozar | Türkçe'ye uygun normalizasyon |
| Chunking × kök bulucu × arama × embedding kombinasyonlarını ölçen açık benchmark yok | `turkrag-bench` ve [LEADERBOARD](bench/LEADERBOARD.md) |

### Kurulum

```bash
pip install turkrag                 # çekirdek: text, chunking, stem, BM25
pip install "turkrag[vector]"       # + sentence-transformers ile vektör arama
pip install "turkrag[langchain]"    # + LangChain entegrasyonu
pip install "turkrag[bench]"        # + benchmark CLI
```

### Hızlı başlangıç

```python
from turkrag.chunking import SentenceChunker
from turkrag.retrieval import HybridRetriever

chunks = SentenceChunker(max_chars=800, overlap_sentences=1).split(metin)
retriever = HybridRetriever.from_texts(
    chunks, embedding_model="intfloat/multilingual-e5-small", stemmer="snowball"
)
sonuclar = retriever.search("Türkiye'nin en uzun nehri hangisidir?", k=5)
```

### İlk sonuçlar / First results

TurHistQuAD (1.024 soru), belge düzeyinde nDCG@10, CPU. Tamamı: [LEADERBOARD](bench/LEADERBOARD.md).

| Yöntem / Method | En iyi yapılandırma / Best config | nDCG@10 |
|---|---|---:|
| hybrid (RRF) | zemberek + multilingual-e5-base, window-2-1 | **0.573** |
| hybrid (RRF) | prefix + multilingual-e5-small, window-2-1 | 0.567 |
| vector | multilingual-e5-base, sentence-300-0 | 0.564 |
| bm25 | zemberek, sentence-300-1 | 0.553 |
| bm25 | kök bulmasız / no stemming, sentence-300-1 | 0.523 |

### Katkı

İlk katkını 15 dakikada yapabilirsin: [CONTRIBUTING.md](CONTRIBUTING.md) ·
[İlk katkı için uygun işler](docs/good-first-issues.md)

---

## English

TürkRAG does **not** replace LangChain or LlamaIndex; it is a Turkish-specific layer on top of them:
abbreviation-aware sentence splitting, chunkers that never cut a sentence, stem-aware BM25,
Turkish case/circumflex normalization, dense and hybrid (RRF) retrieval, and `turkrag-bench`, an
open benchmark that measures chunker × stemmer × retriever × embedding-model combinations in a full
retrieval pipeline.

```bash
pip install "turkrag[vector]"
```

See the quick start above. Contributions are welcome: [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Katkıcılar / Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/AbuzerHarunOzarslan"><img src="https://avatars.githubusercontent.com/AbuzerHarunOzarslan?s=100" width="100px;" alt=""/><br /><sub><b>Abuzer Harun Özarslan</b></sub></a><br /><a href="#code-AbuzerHarunOzarslan" title="Code">💻</a> <a href="#maintenance-AbuzerHarunOzarslan" title="Maintenance">🚧</a></td>
    </tr>
  </tbody>
</table>
<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->
<!-- ALL-CONTRIBUTORS-LIST:END -->

## Lisans / License

[Apache-2.0](LICENSE)
