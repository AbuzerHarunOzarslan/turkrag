# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/), versioning: [SemVer](https://semver.org/).

## [Unreleased]

### Added
- `scidocs-tr` (TR-MTEB scientific citation retrieval, CC BY 4.0) in the benchmark grid (#12).

## [0.2.0] - 2026-12-13

### Added
- `Chunk.to_dict()` and `Chunk.from_dict()` for converting chunks to and from plain dictionaries (#7).
- `load_stopwords()` and a bundled Turkish stopword list (#2).
- `length_function` on `SentenceChunker` and `ParagraphChunker`, so chunk size can be measured in words or tokens instead of characters (#5).
- `HybridRetriever(fusion="weighted")` and `weighted_score_fusion`, min-max normalizing retriever scores before applying weights (#9).
- `docs/guide/llamaindex.md` and `examples/llamaindex_quickstart.py`, showing `TurkishNodeParser` inside a local `VectorStoreIndex` (#15).
- `split_glued` option on `SentenceSplitter` to split glued sentence boundaries while preserving URLs, decimals and dates (#3).
- `MarkdownHeaderChunker` registered as `markdown`, splitting at `#` headings and recording the heading path in `Chunk.metadata["headings"]` (#4).
- `SemanticChunker` registered as `semantic`, splitting when neighbouring sentence embeddings fall below a cosine-similarity threshold (#6).
- `turkrag-bench run --dry-run` prints the selected benchmark cells without loading datasets or models or writing results.
- `protected_words` parameter to `SnowballStemmer` to preserve specific words without stemming (#19).
- BM25 stemmer × chunker nDCG@10 pivot table in the rendered leaderboard (#26).

### Fixed
- Sentence splitter no longer ends sentences after the abbreviations `yön.`, `gnl.`, `kom.`, `üniv.` and `bşk.yrd.` (#20).

### Security
- `turkrag-bench` refuses model cards that set `trust_remote_code` unless `TURKRAG_ALLOW_REMOTE_CODE=1` is set.
- `SECURITY.md` with private vulnerability reporting.

## [0.1.0] - 2026-11-30

First public release.

### Added
- `turkrag.stem`: `Stemmer` interface and registry with Snowball (default), prefix (F5), Zemberek (optional) and identity stemmers.
- `turkrag.retrieval.BM25Retriever`: stem-aware BM25 (Okapi with Lucene IDF, BM25L, BM25+), stopwords, chunk metadata.
- `turkrag.chunking`: `SentenceChunker`, `ParagraphChunker`, `WindowChunker` with exact character offsets; chunker registry.
- `turkrag.text`: Turkish casing, normalization, tokenization, abbreviation dictionary and sentence splitter.
- `VectorRetriever` (sentence-transformers or any `Embedder`, automatic E5/BGE/Nomic prefixes), `HybridRetriever` and `reciprocal_rank_fusion`.
- `turkrag.integrations`: LangChain `TurkishTextSplitter` / `TurkRAGRetriever`, LlamaIndex `TurkishNodeParser`.
- `turkrag-bench` CLI (`run`, `leaderboard`, `list`): chunker × stemmer × retriever × model grid, Recall@5/10, MRR@10, nDCG@10, index time and query latency; YAML model cards; TurHistQuadRetrieval loader (MIT).
- `turkrag-bench compare A B`: paired bootstrap (10,000 resamples, fixed seed) with mean difference, 95% CI and p-value; `turkrag.bench.stats` (`paired_bootstrap`, `bootstrap_ci`, `holm`). Result files store per-query nDCG@10, MRR@10 and Recall@5; the leaderboard shows a 95% CI for nDCG@10.
- `bench/FINDINGS.md`: significance-tested findings on TurHistQuAD (24 comparisons, Holm-corrected).
- Documentation site (MkDocs Material): quickstart, user guide (text, chunking, stemming, retrieval, LangChain/LlamaIndex, benchmark), API reference; example notebook `examples/quickstart.ipynb`; 15 good first issue drafts.

[Unreleased]: https://github.com/AbuzerHarunOzarslan/turkrag/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/AbuzerHarunOzarslan/turkrag/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/AbuzerHarunOzarslan/turkrag/releases/tag/v0.1.0
