---
license: cc-by-sa-4.0
task_categories:
- question-answering
language:
- tr
tags:
- retrieval
- rag
- mteb
source: mteb/turkish-rag-eval
---

# turkishrag

Hand-written Turkish questions over Turkish Wikipedia health articles, packaged as
a retrieval task. Each question is labelled with the Wikipedia passage (at most
700 characters, split on section headings) that contains its answer span.

- **Source:** [`mteb/turkish-rag-eval`](https://huggingface.co/datasets/mteb/turkish-rag-eval) (MTEB task `TurkishRAGEvalRetrieval`)
- **Original:** <https://github.com/RizgarOzan/turkish-rag-eval>
- **License:** CC-BY-SA-4.0
- **Size:** 54 passages, 58 queries, 58 relevance judgements (27 distinct relevant documents)
- **Language:** Turkish (`tr`)

## Layout

This dataset ships **JSONL** files rather than parquet:

- `corpus.jsonl` — `{"_id", "title", "text"}`
- `queries.jsonl` — `{"_id", "text", "answer_span"}`
- `qrels/test.jsonl` — `{"query-id", "corpus-id", "score"}`

`turkrag`'s `load_mteb_retrieval` loader handles both parquet and JSONL layouts
transparently, so this dataset uses the same code path as the parquet-based ones.

## Notes

The corpus documents are full Wikipedia health articles (some quite long), so the
default `sentence-300-*` and `window-2-1` chunkers apply. The answer span is
provided in the queries file for reference but is not used as a qrel.

## Citation

```bibtex
@misc{rizgar2024turkishrageval,
  author = {Rizgar Ozan},
  title  = {Turkish RAG Eval},
  year   = {2024},
  url    = {https://github.com/RizgarOzan/turkish-rag-eval}
}
```