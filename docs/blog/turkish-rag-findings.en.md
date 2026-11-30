# TürkRAG v0.1.0: An Open Benchmark and Layer Library for Turkish RAG Pipelines

> **Draft**, not yet published. Numbers checked against [bench/FINDINGS.md](https://github.com/AbuzerHarunOzarslan/turkrag/blob/main/bench/FINDINGS.md).

We released `turkrag` v0.1.0 on PyPI (`pip install turkrag`). This post summarizes why we built it, how we measured it, and what `turkrag-bench` reveals about Turkish retrieval.

## Problem

Mainstream RAG tools (LangChain, LlamaIndex) assume English. Turkish is agglutinative: "kitaplarımızdan" (from our books) does not match "kitap" (book) in standard analyzers. Sentence splitters break on Turkish abbreviations and numbers such as "Dr.", "vb." and "10.30". Dotted İ/ı case conversion breaks in standard libraries. TR-MTEB scores embedding models, but no open benchmark jointly measured chunking × stemming × search method × model choices inside a full retrieval pipeline.

## Approach

TürkRAG does not replace LangChain or LlamaIndex; it adds a Turkish layer on top: an abbreviation-aware sentence splitter, chunkers that never cut a sentence, stemmed BM25 (Snowball, prefix/F5, Zemberek), vector and hybrid (RRF) retrieval, and adapters for both frameworks. `turkrag-bench` runs **96 configurations**: for each of 4 chunkers, BM25 with 4 stemming options, vector search with 4 embedding models, and their 16 hybrid combinations.

## How We Measured

**Data:** TurHistQuAD (MIT, history/tech texts). 1,024 questions, 1,213 docs. 2 relevant docs per question (context paragraph + short answer span).

**Metric:** nDCG@10, document-level.

**Significance:** Paired bootstrap per question (10,000 resamples, fixed seed). Holm–Bonferroni correction across **24 planned comparisons**. Anyone can rerun `turkrag-bench compare A B` with the same method.

## Key Findings (Statistically Significant after Holm)

All intervals are 95% CIs.

| Comparison | Mean Δ nDCG@10 | 95% CI | Note |
| :--- | :---: | :---: | :--- |
| **Chunking (BM25):** sentence-300-0 vs Full doc | **+0.083** | [+0.072, +0.094] | 0.438 → 0.521 |
| **Chunking (e5-base Vector):** sentence-300-0 vs Full doc | **+0.064** | [+0.054, +0.075] | |
| **Stemming (BM25):** 3 stemmers × 4 chunkers = 12 comparisons | **+0.016 – +0.035** | All significant | Max: Zemberek +0.030 [+0.021, +0.039] (sentence-300-0) |
| **Model:** multilingual-e5-base vs bert-base-turkish-nli-stsb | **+0.114** | [+0.101, +0.128] | |
| **Model:** multilingual-e5-base vs multilingual-e5-small | **+0.015** | [+0.008, +0.022] | |

**Takeaway:** Chunking strategy has the largest single effect. Stemming improves BM25 in every tested config. Embedding model choice dominates vector search.

## No Significant Difference (Honest Nulls)

These comparisons fell short after Holm correction (no evidence of difference):

*   **Best Hybrid (Zemberek + e5-base, 0.573) vs Best Vector (e5-base, 0.564):** Δ +0.009 [+0.001, +0.016]. Raw p = 0.03, **Holm p = 0.15**. It would look significant in isolation, but not after correction.
*   **Zemberek vs Snowball:** Δ +0.009, **Holm p = 0.053**.
*   **Prefix/F5 vs Snowball:** Δ +0.003, **p = 0.52**. Cheap prefix stemmer matches Snowball.
*   **Sentence overlap:** Δ +0.002, **p = 0.16**. No gain.
*   **Best Vector (0.564) vs Best BM25 (Zemberek, 0.553):** **Holm p = 0.17**. Stemmed BM25: **2.8 ms/query**; e5-base vector: **57 ms (CPU)**. Stemmed BM25 matches it at a fraction of the cost.

## Limitations

*   Single dataset (history/tech QA).
*   One gold doc per question is a short answer span (few words), limiting lexical match ceiling.
*   Retrieval only (no LLM answer quality).
*   Four open models, CPU only.
*   BM25 (k1, b) and RRF hyperparameters not tuned (defaults used).

## Contributing

15 good first issues are open. The most valuable contributions are **new Turkish datasets and models**: they are the only way to find out whether these findings generalize.

## Install & Links

```bash
pip install turkrag
```

*   **GitHub:** https://github.com/AbuzerHarunOzarslan/turkrag
*   **Docs:** https://abuzerharunozarslan.github.io/turkrag/
*   **Findings:** [bench/FINDINGS.md](https://github.com/AbuzerHarunOzarslan/turkrag/blob/main/bench/FINDINGS.md)
*   **Dataset:** [mteb/TurHistQuadRetrieval](https://huggingface.co/datasets/mteb/TurHistQuadRetrieval) (MIT)
