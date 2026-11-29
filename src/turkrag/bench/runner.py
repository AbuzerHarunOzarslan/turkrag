"""Run the chunker x stemmer x retriever x model grid and write result files."""

from __future__ import annotations

import json
import math
import platform
import re
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from turkrag import __version__
from turkrag.bench.config import BenchConfig, ChunkerSpec, ModelSpec
from turkrag.bench.datasets import RetrievalDataset, load_dataset
from turkrag.bench.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from turkrag.chunking.base import get_chunker
from turkrag.retrieval.base import Retriever
from turkrag.retrieval.bm25 import BM25Retriever
from turkrag.retrieval.embeddings import Embedder, SentenceTransformerEmbedder
from turkrag.retrieval.fusion import HybridRetriever
from turkrag.retrieval.vector import VectorRetriever
from turkrag.stem.base import get_stemmer

__all__ = ["PER_QUERY_METRICS", "RunResult", "evaluate", "run_grid", "write_result"]

PER_QUERY_METRICS = ("ndcg@10", "mrr@10", "recall@5")

Log = Callable[[str], None]


@dataclass
class RunResult:
    """Metrics and timings of one grid cell.

    Attributes:
        dataset: Dataset name.
        chunker: Chunker id (``"none"`` = whole documents).
        retriever: ``bm25``, ``vector`` or ``hybrid``.
        stemmer: Stemmer name, or ``"-"`` when not used.
        model: Embedding model name, or ``"-"`` when not used.
        metrics: ``recall@5``, ``recall@10``, ``mrr@10``, ``ndcg@10``.
        index_seconds: Time to chunk the corpus and build the index (model
            loading excluded).
        query_ms_mean: Mean single-query latency in milliseconds.
        query_ms_p95: 95th percentile single-query latency.
        n_chunks: Number of indexed chunks.
        n_queries: Number of evaluated queries.
        environment: Library versions and platform (no machine identifiers).
        created_at: UTC timestamp.
        per_query: Per-query scores for significance tests:
            ``{"ndcg@10": {query_id: score}, "mrr@10": {...}, "recall@5": {...}}``.
    """

    dataset: str
    chunker: str
    retriever: str
    stemmer: str
    model: str
    metrics: dict[str, float]
    index_seconds: float
    query_ms_mean: float
    query_ms_p95: float
    n_chunks: int
    n_queries: int
    environment: dict[str, str] = field(default_factory=dict)
    created_at: str = ""
    per_query: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Filename-safe identifier of the grid cell."""
        parts = [self.dataset, self.chunker, self.retriever, self.stemmer, self.model]
        return "__".join(re.sub(r"[^A-Za-z0-9._-]+", "_", p) for p in parts)


def _environment() -> dict[str, str]:
    env = {
        "turkrag": __version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
    }
    for module in ("sentence_transformers", "torch", "rank_bm25"):
        mod = sys.modules.get(module)
        version = getattr(mod, "__version__", None) if mod else None
        if version:
            env[module] = str(version)
    return env


def evaluate(
    retriever: Retriever,
    chunk_doc_ids: Sequence[str],
    dataset: RetrievalDataset,
    k: int = 10,
) -> tuple[dict[str, float], list[float], dict[str, dict[str, float]]]:
    """Evaluate a chunk retriever at document level.

    Chunks are mapped back to their source documents; a document's rank is the
    rank of its best chunk (max-pooling), as in BEIR passage-level evaluation.

    Args:
        retriever: Retriever indexed over chunks.
        chunk_doc_ids: Source document id of each chunk (same order as indexed).
        dataset: The dataset (queries and qrels).
        k: Depth of the document ranking.

    Returns:
        ``(metrics, latencies_ms, per_query)`` where ``per_query`` maps each of
        :data:`PER_QUERY_METRICS` to ``{query_id: score}``.
    """
    chunks_per_doc = len(chunk_doc_ids) / max(len(set(chunk_doc_ids)), 1)
    depth = min(len(chunk_doc_ids), max(k, math.ceil(k * chunks_per_doc * 2)))
    sums = {"recall@5": 0.0, "recall@10": 0.0, "mrr@10": 0.0, "ndcg@10": 0.0}
    latencies: list[float] = []
    per_query: dict[str, dict[str, float]] = {m: {} for m in PER_QUERY_METRICS}
    for qid, query in dataset.queries.items():
        start = time.perf_counter()
        results = retriever.search(query, k=depth)
        latencies.append((time.perf_counter() - start) * 1000)
        ranked: list[str] = []
        for r in results:
            doc = chunk_doc_ids[r.index]
            if doc not in ranked:
                ranked.append(doc)
            if len(ranked) == k:
                break
        rel = dataset.qrels[qid]
        scores = {
            "recall@5": recall_at_k(ranked, rel, 5),
            "recall@10": recall_at_k(ranked, rel, 10),
            "mrr@10": mrr_at_k(ranked, rel, 10),
            "ndcg@10": ndcg_at_k(ranked, rel, 10),
        }
        for name, value in scores.items():
            sums[name] += value
            if name in per_query:
                per_query[name][qid] = round(value, 4)
    n = max(len(dataset.queries), 1)
    metrics = {name: round(total / n, 4) for name, total in sums.items()}
    return metrics, latencies, per_query


def _chunk_corpus(dataset: RetrievalDataset, spec: ChunkerSpec) -> tuple[list[str], list[str]]:
    if spec.name == "none":
        ids = list(dataset.corpus)
        return [dataset.corpus[i] for i in ids], ids
    chunker = get_chunker(spec.name, **spec.params)
    texts: list[str] = []
    ids = []
    for doc_id, text in dataset.corpus.items():
        pieces = chunker.split(text) or [text]  # keep empty/whitespace docs indexable
        texts.extend(pieces)
        ids.extend([doc_id] * len(pieces))
    return texts, ids


def write_result(result: RunResult, output_dir: Path) -> Path:
    """Write one result as pretty-printed JSON.

    Args:
        result: The result.
        output_dir: Destination folder (created if needed).

    Returns:
        The written path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{result.key}.json"
    data = asdict(result)
    per_query = data.pop("per_query")
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if per_query:
        # One line per metric keeps the files small and the diffs readable.
        body = ",\n".join(
            f"    {json.dumps(name)}: {json.dumps(scores, separators=(',', ':'))}"
            for name, scores in per_query.items()
        )
        text = text[: -len("\n}")] + ',\n  "per_query": {\n' + body + "\n  }\n}"
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path


def _make_embedder(spec: ModelSpec) -> Embedder:
    return SentenceTransformerEmbedder(
        spec.model_id,
        query_prefix=spec.query_prefix,
        document_prefix=spec.document_prefix,
        batch_size=spec.batch_size,
        model_kwargs=spec.model_kwargs,
    )


def run_grid(  # noqa: PLR0912 - one loop per grid axis reads best inline
    config: BenchConfig,
    output_dir: Path,
    limit_queries: int | None = None,
    log: Log = print,
    embedder_factory: Callable[[ModelSpec], Embedder] = _make_embedder,
    dataset_loader: Callable[[str], RetrievalDataset] = load_dataset,
) -> list[RunResult]:
    """Run every cell of the grid and write one JSON file per cell.

    BM25 indexes are built once per (chunker, stemmer), vector indexes once per
    (chunker, model); hybrid cells reuse both, so their index time is the sum.

    Args:
        config: The experiment grid.
        output_dir: Where to write ``*.json`` results.
        limit_queries: Evaluate only the first N queries (quick smoke runs).
        log: Progress logger.
        embedder_factory: Builds an embedder from a model card (injectable for tests).
        dataset_loader: Loads a dataset by name (injectable for tests).

    Returns:
        All results.
    """
    results: list[RunResult] = []
    env = _environment()
    embedders: dict[str, Embedder] = {}
    use_bm25 = bool({"bm25", "hybrid"} & set(config.retrievers))
    use_vector = bool({"vector", "hybrid"} & set(config.retrievers))
    stemmer_names = []
    for name in config.stemmers:
        try:
            get_stemmer(name)  # fail early (and load heavy resources once)
            stemmer_names.append(name)
        except ImportError as exc:
            log(f"! skipping stemmer {name!r}: {exc}")

    def record(
        dataset: str, chunker: str, retriever_name: str, stemmer: str, model: str,
        retriever: Retriever, ids: list[str], data: RetrievalDataset, index_s: float,
    ) -> None:  # fmt: skip
        metrics, lat, per_query = evaluate(retriever, ids, data, k=config.k)
        result = RunResult(
            dataset=dataset,
            chunker=chunker,
            retriever=retriever_name,
            stemmer=stemmer,
            model=model,
            metrics=metrics,
            index_seconds=round(index_s, 3),
            query_ms_mean=round(statistics.fmean(lat), 2) if lat else 0.0,
            query_ms_p95=round(sorted(lat)[int(0.95 * (len(lat) - 1))], 2) if lat else 0.0,
            n_chunks=len(ids),
            n_queries=len(data.queries),
            environment=env,
            created_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            per_query=per_query,
        )
        write_result(result, output_dir)
        results.append(result)
        log(
            f"  {retriever_name:<7} stemmer={stemmer:<9} model={model:<32} "
            f"nDCG@10={metrics['ndcg@10']:.4f} R@5={metrics['recall@5']:.4f} "
            f"index={index_s:.1f}s query={result.query_ms_mean:.1f}ms"
        )

    for dataset_name in config.datasets:
        data = dataset_loader(dataset_name).limit(limit_queries)
        log(f"# dataset {dataset_name}: {data.stats()}")
        for spec in config.chunkers:
            t0 = time.perf_counter()
            texts, ids = _chunk_corpus(data, spec)
            chunk_s = time.perf_counter() - t0
            log(f"## chunker {spec.id}: {len(texts)} chunks ({chunk_s:.2f}s)")

            bm25: dict[str, tuple[BM25Retriever, float]] = {}
            if use_bm25:
                for name in stemmer_names:
                    stemmer = get_stemmer(name)  # fresh instance: no word cache carried over
                    t0 = time.perf_counter()
                    bm25[name] = (BM25Retriever(texts, stemmer=stemmer), time.perf_counter() - t0)
                    if "bm25" in config.retrievers:
                        retriever, build_s = bm25[name]
                        record(dataset_name, spec.id, "bm25", name, "-", retriever, ids, data,
                               chunk_s + build_s)  # fmt: skip

            vectors: dict[str, tuple[VectorRetriever, float]] = {}
            if use_vector:
                for model in config.models:
                    if model.name not in embedders:
                        log(f"  loading model {model.model_id}")
                        embedders[model.name] = embedder_factory(model)
                    t0 = time.perf_counter()
                    vec = VectorRetriever(texts, embedding_model=embedders[model.name])
                    vectors[model.name] = (vec, time.perf_counter() - t0)
                    if "vector" in config.retrievers:
                        record(dataset_name, spec.id, "vector", "-", model.name, vec, ids, data,
                               chunk_s + vectors[model.name][1])  # fmt: skip

            if "hybrid" in config.retrievers:
                for s_name, (bm, bm_s) in bm25.items():
                    for m_name, (vec, vec_s) in vectors.items():
                        hybrid = HybridRetriever([bm, vec])
                        record(dataset_name, spec.id, "hybrid", s_name, m_name, hybrid, ids,
                               data, chunk_s + bm_s + vec_s)  # fmt: skip
    return results
