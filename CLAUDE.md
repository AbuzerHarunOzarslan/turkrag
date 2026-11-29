# TürkRAG (turkrag)

Türkçe RAG için açık kaynak Python kütüphanesi + benchmark. Plan: 6 faz (text → chunking → stem+BM25 → vektör/RRF/LangChain → turkrag-bench → docs/good-first-issues).

## Komutlar
- `uv sync` · `uv run pytest` · `uv run ruff check .` · `uv run ruff format .`
- mypy (bu makinede Akıllı Uygulama Denetimi derlenmiş mypy'yi engelliyor): `uv run --no-sync --with "mypy==1.15.0" --no-binary-package mypy python -m mypy`
- Doctest: `uv run pytest --doctest-modules src tests` · Docs: `uv run python -m mkdocs build --strict` (exe engelli, `python -m` kullan)

## Kararlar / tercihler
- src/ düzeni, hatchling, Python ≥3.10, Apache-2.0, GitHub: AbuzerHarunOzarslan/turkrag, pyproject'te e-posta YOK.
- Kod adları + docstring İngilizce; README/CONTRIBUTING/docs TR+EN.
- Şapka: `normalize()` varsayılan korur; `search_key()`/`tokenize()` sadeleştirir.
- Ağır bağımlılıklar extra + fonksiyon içi import; çekirdek: snowballstemmer, rank-bm25, numpy.
- Her modülde `base.py` arayüz + registry (string adla seçim).
- git push / GitHub repo-issue / PyPI yayını öncesi kullanıcı onayı şart.

## Tuzaklar
- Write aracı `\uXXXX` kaçışlarını gerçek karakterlere çeviriyor → görünmez karakterler kaynakta kalıyor. Yazdıktan sonra kontrol et (ruff PLE2515 bir kısmını yakalar).
- Git Bash heredoc'larında uzun/çok tırnaklı içerik bozulabiliyor; test dosyalarını Write ile yaz.
- ruff `--unsafe-fixes` backslash içeren docstring'i `r"""` yapıyor → doctest içindeki çift ters bölü bozulur; raw docstring'de tek ters bölü (`\n`) kullan.

## Yapılanlar
- 2026-11-29: Faz 1 — iskelet, CI/release, topluluk dosyaları, turkrag.text (+89 test).
- 2026-11-29: Faz 2 — turkrag.chunking (Sentence/Paragraph/Window, `_packing.pack`, `_registry.Registry`).
- 2026-11-29: Faz 3 — turkrag.stem (snowball/prefix/zemberek-lemma/none) + BM25Retriever (Okapi IDF Lucene formülüyle, küçük korpusta 0 olmasın diye). zemberek extra `setuptools<81` ister (pkg_resources). mypy python_version=3.12 (numpy 2.5 stub).
- 2026-11-30: Faz 4 — VectorRetriever + Embedder protokolü, HybridRetriever (RRF), LangChain/LlamaIndex adaptörleri. Testlerde model indirmeyen TrigramEmbedder (tests/retrieval/conftest.py), gerçek model testi slow. Kök conftest.py extra yoksa entegrasyon doctestlerini atlar. Çekirdek-only test: UV_PROJECT_ENVIRONMENT=<scratch>/core-venv uv sync --locked + python -m pytest.
