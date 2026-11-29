# Katkı Rehberi / Contributing Guide

[Türkçe](#türkçe) · [English](#english)

---

## Türkçe

TürkRAG'e katkı vermeyi düşündüğün için teşekkürler! İlk katkın için büyük bir özellik yazman
gerekmiyor: bir kısaltma eklemek, bir test cümlesi yazmak ya da dokümandaki bir hatayı düzeltmek
de değerli bir katkıdır.

### 15 dakikada ilk katkı

**1. Hazırlık (5 dk)**

[uv](https://docs.astral.sh/uv/getting-started/installation/) kurulu olmalı. Sonra:

```bash
# GitHub'da repoyu fork'la, sonra:
git clone https://github.com/<kullanici-adin>/turkrag.git
cd turkrag
uv sync                      # sanal ortamı ve geliştirme araçlarını kurar
uv run pytest                # her şey yeşil olmalı
```

**2. Bir iş seç (2 dk)**

- [`good first issue`](https://github.com/AbuzerHarunOzarslan/turkrag/labels/good%20first%20issue)
  etiketli bir issue seç ve "Bunu ben alıyorum" yaz.
- Ya da [docs/good-first-issues.md](docs/good-first-issues.md) listesine bak.
- En kolay başlangıç: `src/turkrag/text/data/abbreviations.txt` dosyasına eksik bir kısaltma ekle.

**3. Değişikliği yap (5 dk)**

```bash
git checkout -b kisaltma-ekle-yon
# Örnek: abbreviations.txt dosyasında [nonfinal] bölümüne "yön" satırını ekle,
# tests/text/test_sentences.py içindeki CASES listesine bir örnek cümle ekle.
```

**4. Kontrol et ve gönder (3 dk)**

```bash
uv run ruff format .
uv run ruff check .
uv run mypy
uv run pytest
git commit -am "text: 'Yön.' kısaltmasını ekle"
git push origin kisaltma-ekle-yon
```

GitHub'da Pull Request aç. Şablon seni yönlendirecek. Birleştirildikten sonra adın
[katkıcılar listesine](README.md#katkıcılar--contributors) eklenir.

### Proje yapısı

```
src/turkrag/
├── text/          # normalizasyon, büyük-küçük harf, tokenizer, cümle bölme (bağımlılıksız)
├── chunking/      # Chunker arayüzü + SentenceChunker, ParagraphChunker, WindowChunker
├── stem/          # Stemmer arayüzü + Snowball (varsayılan), Zemberek (isteğe bağlı)
├── retrieval/     # BM25, vektör arama, HybridRetriever (RRF)
├── integrations/  # LangChain, LlamaIndex adaptörleri
└── bench/         # turkrag-bench CLI
bench/             # benchmark yapılandırmaları, sonuçlar, LEADERBOARD.md
tests/             # src/ ile aynı klasör yapısı
```

### Yeni bileşen eklemek

Her modülün `base.py` dosyasında küçük bir arayüz var. Yeni bir **stemmer**, **chunker** ya da
**retriever** eklemek için o arayüzü uygulayan **tek bir sınıf** yazman ve kaydetmen yeterli:

```python
# src/turkrag/stem/benim_stemmer.py
from turkrag.stem.base import Stemmer, register_stemmer


@register_stemmer("benim")
class BenimStemmer(Stemmer):
    """Kısa açıklama."""

    def stem(self, word: str) -> str: ...
```

Ardından `tests/stem/test_benim_stemmer.py` ekle. Ortak davranış testleri
(`tests/stem/test_contract.py`) kayıtlı tüm stemmer'larda otomatik çalışır.

Benchmark'a **yeni bir embedding modeli** eklemek için kod yazman gerekmez:
`bench/configs/models/` altına tek bir YAML dosyası ekle (bkz. oradaki örnekler).

### Kurallar

- **Kod dili:** sınıf/fonksiyon adları, docstring'ler ve yorumlar İngilizce. Issue ve PR'larda
  Türkçe ya da İngilizce yazabilirsin.
- **Public API:** tip ipuçları ve Google tarzı docstring zorunlu (`ruff` ve `mypy --strict`
  kontrol eder).
- **Testler:** her davranış değişikliği bir test ile gelmeli. İnternete ya da model indirmeye
  ihtiyaç duyan testleri `@pytest.mark.slow` ile işaretle.
- **Commit'ler:** küçük ve tek konulu. Önerilen biçim: `modül: ne yapıldı`
  (ör. `chunking: WindowChunker'a stride parametresi ekle`).
- **Bağımlılık:** çekirdeğe yeni bağımlılık ekleme; ağır paketler `pyproject.toml` içinde
  isteğe bağlı bir extra olmalı ve fonksiyon içinde import edilmeli.
- Davranış kuralları: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

### Windows notu

"Akıllı Uygulama Denetimi" açıksa `uv run mypy` engellenebilir. O durumda şunu kullan:
`uv run --with "mypy==1.15.0" --no-binary-package mypy python -m mypy`

---

## English

Thanks for considering a contribution! Your first contribution does not have to be a big feature:
adding an abbreviation, a test sentence or a docs fix is valuable.

### First contribution in 15 minutes

1. **Setup (5 min).** Install [uv](https://docs.astral.sh/uv/getting-started/installation/), fork the
   repo, then `git clone`, `cd turkrag`, `uv sync`, `uv run pytest`.
2. **Pick a task (2 min).** Take an issue labelled
   [`good first issue`](https://github.com/AbuzerHarunOzarslan/turkrag/labels/good%20first%20issue)
   or one from [docs/good-first-issues.md](docs/good-first-issues.md). The easiest start: add a
   missing abbreviation to `src/turkrag/text/data/abbreviations.txt` plus a test sentence in
   `tests/text/test_sentences.py`.
3. **Make the change (5 min)** on a new branch.
4. **Check and submit (3 min):** `uv run ruff format .`, `uv run ruff check .`, `uv run mypy`,
   `uv run pytest`, then push and open a pull request. After merge you are added to the
   contributors list.

### Adding a component

Each module has a small interface in `base.py`. A new stemmer, chunker or retriever is **one class**
implementing that interface plus a registration decorator (see the Turkish section above for an
example) and a test file. Shared contract tests run automatically for every registered component.
Adding an embedding model to the benchmark needs no code: drop one YAML file into
`bench/configs/models/`.

### Rules

- Identifiers, docstrings and comments in English; issues and PRs in Turkish or English.
- Type hints and Google-style docstrings are required on the public API (`ruff`, `mypy --strict`).
- Every behaviour change comes with a test; mark tests that need network/model downloads with
  `@pytest.mark.slow`.
- Small, focused commits: `module: what changed`.
- No new core dependencies; heavy packages go into an optional extra and are imported lazily.
- Be kind: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
