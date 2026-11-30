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
- Git Bash heredoc'larında uzun/çok tırnaklı içerik bozulabiliyor; test dosyalarını Write ile yaz. Heredoc içinde çift ters bölü tek ters bölüye iner; ters bölü içeren düzenlemeleri Edit/Write ile ya da Python'da `chr(92)` ile yap.
- Uzun arka plan işleri (tam grid) bellek baskısında Claude Code tarafından durdurulabilir; grid'i chunker başına ayrı `--chunkers X --no-leaderboard` çağrılarıyla çalıştır.
- Windows konsolu cp1254: Unicode yazdıran betiklerde `PYTHONIOENCODING=utf-8`.
- Google docstring'de `Example:` değil `Examples:` yaz; aksi halde mkdocstrings doctest çıktısını çapraz referans sanıp `--strict` derlemesini düşürür.
- `ruff format` Markdown'daki ```python bloklarını da biçimlendirir (docs/ dahil).
- Benchmark çalışırken `uv sync` yapma (venv kullanımda); docs derlemesi için: `uv run --no-sync --with mkdocs-material --with "mkdocstrings[python]" python -m mkdocs build --strict`.
- ruff `--unsafe-fixes` backslash içeren docstring'i `r"""` yapıyor → doctest içindeki çift ters bölü bozulur; raw docstring'de tek ters bölü (`\n`) kullan.

## Yapılanlar
- 2026-11-29: Faz 1 — iskelet, CI/release, topluluk dosyaları, turkrag.text (+89 test).
- 2026-11-29: Faz 2 — turkrag.chunking (Sentence/Paragraph/Window, `_packing.pack`, `_registry.Registry`).
- 2026-11-29: Faz 3 — turkrag.stem (snowball/prefix/zemberek-lemma/none) + BM25Retriever (Okapi IDF Lucene formülüyle, küçük korpusta 0 olmasın diye). zemberek extra `setuptools<81` ister (pkg_resources). mypy python_version=3.12 (numpy 2.5 stub).
- 2026-11-30: Faz 4 — VectorRetriever + Embedder protokolü, HybridRetriever (RRF), LangChain/LlamaIndex adaptörleri. Testlerde model indirmeyen TrigramEmbedder (tests/retrieval/conftest.py), gerçek model testi slow. Kök conftest.py extra yoksa entegrasyon doctestlerini atlar. Çekirdek-only test: UV_PROJECT_ENVIRONMENT=<scratch>/core-venv uv sync --locked + python -m pytest.
- 2026-11-30: Faz 5 — turkrag-bench CLI (run/leaderboard/list), bench/configs (grid.yaml + model YAML'ları), TurHistQuAD yükleyici (MIT, hub + pyarrow.parquet; `datasets` paketi pyarrow `_fs` engeli yüzünden kullanılmıyor), veri kartı bench/datasets/turhistquad.md. Tam grid 96 hücre ~1 saat.
- 2026-11-30: Faz 6 — docs/quickstart.md, docs/guide/*.md (Nemotron taslağı, Claude düzeltip tüm kod bloklarını çalıştırarak doğruladı), docs/api/*.md, docs/good-first-issues.md (15 iş), examples/quickstart.ipynb.
- 2026-11-30: İlk tam benchmark: 96 sonuç bench/results/ + bench/LEADERBOARD.md commit edildi (en iyi hybrid zemberek+e5-base window-2-1 nDCG@10 0.573).
- 2026-11-30: İstatistik: `turkrag.bench.stats` (eşli bootstrap, holm), `turkrag-bench compare`, sonuç JSON'larında `per_query`, LEADERBOARD'da %95 GA. Grid yeniden koşuldu; `bench/findings.py` → `bench/FINDINGS.md` (24 karşılaştırma, Holm). Anlamlı: parçalama, kök bulma, model; fark yok: hibrit vs vektör, kök bulucu türü, örtüşme. README tablosu buna göre.
- 2026-11-30: Git geçmişindeki e-posta noreply'a yeniden yazıldı (repo-yerel git config noreply).
- 2026-11-30: **v0.1.0 yayında.** Repo https://github.com/AbuzerHarunOzarslan/turkrag (public), PyPI https://pypi.org/project/turkrag/ (Trusted Publisher: release.yml + env `pypi`; yeni sürüm = sürümü artır + `vX.Y.Z` tag push), docs https://abuzerharunozarslan.github.io/turkrag/ (docs.yml, Pages build_type=workflow). 15 good first issue (#1–#15) açıldı. Blog taslakları docs/blog/ (sitede yayımlanmaz: mkdocs exclude_docs); kullanıcı kendisi yayımlayacak.
- 2026-11-30: Güvenlik sıkılaştırma: `pypi` ortamı yalnızca `v*` tag'lerinden yayın; rulesets (main: force-push/silme yasak; `v*` tag: silme/değiştirme yasak — yeni tag oluşturma serbest); Dependabot uyarıları + güvenlik güncellemeleri + .github/dependabot.yml (actions, aylık); SECURITY.md + özel açık bildirimi; model kartında `trust_remote_code` → `TURKRAG_ALLOW_REMOTE_CODE=1` olmadan reddedilir. 62 Dependabot uyarısı (Pillow/filelock yalnızca Python 3.10 çözümü, setuptools zemberek extra) kullanıcı kararıyla "tolerable_risk" gerekçesiyle kapatıldı; Python 3.10 desteği korunuyor.
- 2026-11-30: İlk dış katkıcı: DesolateYH #7'yi aldı (atandı, yönlendirme yorumu yazıldı); PR bekleniyor. Kullanıcının 2 arkadaşı da katkı yapacak: önerilen yol fork + PR (collaborator yetkisi verilmeyecek; verilecekse önce `pypi` ortamına zorunlu onaycı eklenmeli, çünkü yeni `v*` tag'i yayın tetikler). PR gelince: kodu/testleri/CI'ı incele, özet + önerilen yorum sun; birleştirme kararı kullanıcıda.
- 2026-11-30: PR #18 KingEmma7 (#14 `turkrag-bench run --dry-run`, `BenchConfig.retriever_steps()`) squash merge edildi (c5972e9), #14 kapandı. #16 Dependabot (actions v7 vb.) birleşti, Docs+CI yeşil. #17 Tejas3545 #7'yi izinsiz yaptı (kod iyi, CHANGELOG yok, CI onaylanmadı): PR açık tutuldu, Tejas'a #8/#5/#9 önerildi; #7'de DesolateYH'e soruldu — 2026-12-03'e kadar yanıt yoksa #17 değerlendirilecek. Dış PR kodunu yerelde çalıştırmak auto mode'da engelleniyor → CI onayı ya da kullanıcı izni gerekir.
- 2026-11-30: Commit'lerdeki `Co-Authored-By: Claude` satırı korunuyor (GitHub'da "claude" katkıcı görünür; kullanıcı onayladı).
- 2026-11-30: PR #19 Tejas3545 (#8 `protected_words`, `lower_tr`+frozenset) iki tur incelemeden sonra squash merge edildi (5f9977a), #8 kapandı. Her yeni dış commit CI için yeniden onay ister (`gh api -X POST .../actions/runs/<id>/approve`).
- 2026-11-30: abhicodes-007 (yeni hesap, 0 takipçi) #1–#4'ü atanmadan ~25 dk'da 4 PR'la yaptı (#20–#23); dört PR'a düzeltme yorumu yazıldı, yanıt bekleniyor. İnceleme: #20 iyi (CHANGELOG yok); #21 stopword listesinde sayılar (on/üç/otuz/kırk/yüz) + saçma kelimeler (sandan, yattığı, müsait) + tekrar (şöyle), kaynak/lisans belirsiz; #22 glued modda `100.000`/`123.5` bölünüyor, `_DOTTED_NUMBER_RE` varsayılan davranışı da değiştiriyor; #23 raw docstring'de çift ters bölü-n → doctest CI'da düşer, kod bloklarındaki `#` başlık sanılır. CI'lar onay bekliyor (workflow değişikliği yok). #20/#22 test_sentences.py, #22/#23 CHANGELOG çakışır.
- 2026-11-30 (15:20): Yeni PR'lar: #24 abhicodes (#5 length_function; `splitter`'dan önce konumsal eklendi → konumsal çağrıyı kırar, `max_chars` belgesi güncellenmeli), #25 abhicodes (#6 SemanticChunker; doctest `tests.retrieval.conftest`'ten import ediyor, boyut sınırı yok), #26 hdygxsj (#13 BM25 pivot; iyi, CHANGELOG yok; birleşince LEADERBOARD.md yeniden üretilmeli). #20–#23'e henüz yanıt yok.
- 2026-11-30 (15:45): #24/#25/#26'ya yorum yazıldı; #20–#26 CI'ları onaylandı. #26 (hdygxsj) squash merge edildi (196859e), #13 kapandı; CHANGELOG + LEADERBOARD.md (pivot) güncellendi. #27 abhicodes (#9 weighted fusion; span==0 → 0.0 docstring'le çelişiyor, tek sonuçlu listede en iyi belge 0 alıyor; repr/docstring RRF diyor) — yorum taslağı hazır, kullanıcı onayı bekliyor; CI onaylanmadı. Leaderboard yeniden üretimi: `uv run python -m turkrag.bench.cli leaderboard` (exe engelli).
