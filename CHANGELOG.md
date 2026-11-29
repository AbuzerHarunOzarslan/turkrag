# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/), versioning: [SemVer](https://semver.org/).

## [Unreleased]

### Added
- `turkrag.stem`: `Stemmer` interface and registry with Snowball (default), prefix (F5), Zemberek (optional) and identity stemmers.
- `turkrag.retrieval.BM25Retriever`: stem-aware BM25 (Okapi with Lucene IDF, BM25L, BM25+), stopwords, chunk metadata.
- `turkrag.chunking`: `SentenceChunker`, `ParagraphChunker`, `WindowChunker` with exact character offsets; chunker registry.
- `turkrag.text`: Turkish casing, normalization, tokenization, abbreviation dictionary and sentence splitter.
- `VectorRetriever` (sentence-transformers or any `Embedder`, automatic E5/BGE/Nomic prefixes), `HybridRetriever` and `reciprocal_rank_fusion`.
- `turkrag.integrations`: LangChain `TurkishTextSplitter` / `TurkRAGRetriever`, LlamaIndex `TurkishNodeParser`.
- `turkrag-bench` CLI (`run`, `leaderboard`, `list`): chunker × stemmer × retriever × model grid, Recall@5/10, MRR@10, nDCG@10, index time and query latency; YAML model cards; TurHistQuadRetrieval loader (MIT).
- Documentation site (MkDocs Material): quickstart, user guide (text, chunking, stemming, retrieval, LangChain/LlamaIndex, benchmark), API reference; example notebook `examples/quickstart.ipynb`; 15 good first issue drafts.
