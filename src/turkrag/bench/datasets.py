"""Benchmark datasets: a common container and loaders.

A dataset follows the BEIR/MTEB layout: a corpus of documents, a set of queries
and relevance judgements (qrels). Add a dataset by writing a loader function and
decorating it with :func:`register_dataset`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DatasetInfo",
    "RetrievalDataset",
    "available_datasets",
    "dataset_info",
    "load_dataset",
    "load_mteb_retrieval",
    "register_dataset",
]


@dataclass(frozen=True)
class DatasetInfo:
    """Data-card fields shown in the leaderboard.

    Attributes:
        name: Short name used in result files.
        source: Where the data comes from (e.g. a Hugging Face id).
        license: SPDX license identifier.
        description: One-line description.
        citation: Reference to cite.
    """

    name: str
    source: str
    license: str
    description: str = ""
    citation: str = ""


@dataclass
class RetrievalDataset:
    """Corpus, queries and qrels of a retrieval benchmark.

    Attributes:
        info: Data-card information.
        corpus: Document id -> document text.
        queries: Query id -> query text.
        qrels: Query id -> {document id -> relevance grade}.
    """

    info: DatasetInfo
    corpus: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Keep only queries that have at least one relevant document in the corpus.
        self.qrels = {
            qid: {doc: g for doc, g in rels.items() if doc in self.corpus and g > 0}
            for qid, rels in self.qrels.items()
            if qid in self.queries
        }
        self.qrels = {qid: rels for qid, rels in self.qrels.items() if rels}
        self.queries = {qid: self.queries[qid] for qid in self.qrels}

    def limit(self, n_queries: int | None) -> RetrievalDataset:
        """Return a copy with only the first ``n_queries`` queries (for quick runs).

        Args:
            n_queries: Number of queries to keep; ``None`` keeps all.

        Returns:
            A new dataset sharing the same corpus.
        """
        if n_queries is None:
            return self
        keep = sorted(self.queries)[:n_queries]
        return RetrievalDataset(
            info=self.info,
            corpus=self.corpus,
            queries={q: self.queries[q] for q in keep},
            qrels={q: self.qrels[q] for q in keep},
        )

    def stats(self) -> dict[str, Any]:
        """Return basic size statistics."""
        lengths = [len(t) for t in self.corpus.values()]
        return {
            "n_docs": len(self.corpus),
            "n_queries": len(self.queries),
            "n_qrels": sum(len(r) for r in self.qrels.values()),
            "avg_doc_chars": round(sum(lengths) / max(len(lengths), 1), 1),
        }


_LOADERS: dict[str, Callable[..., RetrievalDataset]] = {}
_INFOS: dict[str, DatasetInfo] = {}


def register_dataset(
    name: str, info: DatasetInfo | None = None
) -> Callable[[Callable[..., RetrievalDataset]], Callable[..., RetrievalDataset]]:
    """Register a dataset loader under ``name``.

    Args:
        name: Short dataset name, e.g. ``"turhistquad"``.
        info: Data-card information shown in the leaderboard.

    Returns:
        A decorator for a function returning :class:`RetrievalDataset`.
    """

    def decorator(fn: Callable[..., RetrievalDataset]) -> Callable[..., RetrievalDataset]:
        _LOADERS[name.lower()] = fn
        if info is not None:
            _INFOS[name.lower()] = info
        return fn

    return decorator


def dataset_info(name: str) -> DatasetInfo | None:
    """Return the data card of a registered dataset, if any.

    Args:
        name: Dataset name.

    Returns:
        The :class:`DatasetInfo` or ``None``.
    """
    return _INFOS.get(name.lower())


def available_datasets() -> list[str]:
    """Return the names of all registered datasets."""
    return sorted(_LOADERS)


def load_dataset(name: str, **kwargs: Any) -> RetrievalDataset:
    """Load a registered dataset.

    Args:
        name: Registered dataset name.
        **kwargs: Loader arguments.

    Returns:
        The dataset.

    Raises:
        KeyError: If the name is unknown.
    """
    try:
        loader = _LOADERS[name.lower()]
    except KeyError:
        raise KeyError(
            f"Unknown dataset {name!r}. Available: {', '.join(available_datasets())}"
        ) from None
    return loader(**kwargs)


def load_mteb_retrieval(
    hf_id: str,
    info: DatasetInfo,
    split: str = "test",
    revision: str | None = None,
) -> RetrievalDataset:
    """Load an MTEB-format retrieval dataset (``corpus``/``queries``/``qrels`` configs).

    The parquet files are downloaded with ``huggingface_hub`` (cached locally)
    and read with ``pyarrow``; requires ``pip install "turkrag[bench]"``.
    Documents are ``title + " " + text``, as in MTEB.

    Args:
        hf_id: Hugging Face dataset id.
        info: Data-card information.
        split: Split name.
        revision: Optional git revision (commit hash or tag) for reproducibility.

    Returns:
        The dataset.
    """
    try:
        from huggingface_hub import HfApi, hf_hub_download  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("Benchmarks need: pip install 'turkrag[bench]'") from exc

    files = HfApi().list_repo_files(hf_id, repo_type="dataset", revision=revision)

    def _local_path(remote: str) -> str:
        return hf_hub_download(hf_id, remote, repo_type="dataset", revision=revision)

    def _read_jsonl(path: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as handle:
            for raw in handle:
                stripped = raw.strip()
                if stripped:
                    rows.append(json.loads(stripped))
        return rows

    def _rows(config: str) -> list[dict[str, Any]]:
        # Parquet layout: ``{config}/{split}-*.parquet`` (most MTEB datasets).
        prefix = f"{config}/{split}-"
        parts = sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet"))
        if parts:
            import pyarrow.parquet as pq  # noqa: PLC0415 - optional dependency

            rows: list[dict[str, Any]] = []
            for part in parts:
                rows.extend(pq.read_table(_local_path(part)).to_pylist())
            return rows
        # JSONL layout: ``{config}.jsonl`` + ``{config}/qrels/{split}.jsonl``
        # (e.g. mteb/turkish-rag-eval). This keeps ``load_mteb_retrieval`` usable
        # for MTEB datasets that ship JSONL instead of parquet.
        jsonl = f"{config}.jsonl" if config != "qrels" else f"qrels/{split}.jsonl"
        if jsonl in files:
            return _read_jsonl(_local_path(jsonl))
        raise FileNotFoundError(f"No parquet or jsonl files for {hf_id}:{config}/{split}")

    corpus = {
        str(row["_id"]): f"{row.get('title') or ''} {row['text']}".strip()
        for row in _rows("corpus")
    }
    queries = {str(row["_id"]): str(row["text"]) for row in _rows("queries")}
    qrels: dict[str, dict[str, int]] = {}
    for row in _rows("qrels"):
        qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])
    return RetrievalDataset(info=info, corpus=corpus, queries=queries, qrels=qrels)


TURHISTQUAD_INFO = DatasetInfo(
    name="turhistquad",
    source="mteb/TurHistQuadRetrieval",
    license="MIT",
    description=(
        "Turkish reading-comprehension QA (THQuAD; history and technology texts) as "
        "retrieval. Each question has two relevant documents: its context passage and "
        "the short answer string."
    ),
    citation=(
        "Soygazi et al., THQuAD: Turkish Historic Question Answering Dataset for Reading "
        "Comprehension, UBMK 2021. doi:10.1109/UBMK52708.2021.9559013"
    ),
)


@register_dataset("turhistquad", TURHISTQUAD_INFO)
def load_turhistquad(revision: str | None = None) -> RetrievalDataset:
    """Load TurHistQuadRetrieval (1,213 passages, 1,024 questions; MIT license).

    Args:
        revision: Optional dataset revision.

    Returns:
        The dataset.
    """
    return load_mteb_retrieval("mteb/TurHistQuadRetrieval", TURHISTQUAD_INFO, revision=revision)


TURKISHRAG_INFO = DatasetInfo(
    name="turkishrag",
    source="mteb/turkish-rag-eval",
    license="CC-BY-SA-4.0",
    description=(
        "Hand-written Turkish questions over Turkish Wikipedia health articles; each "
        "question is labelled with the Wikipedia passage (at most 700 characters, split on "
        "section headings) that contains its answer span."
    ),
    citation=("Rizgar Ozan, Turkish RAG Eval. https://github.com/RizgarOzan/turkish-rag-eval"),
)


@register_dataset("turkishrag", TURKISHRAG_INFO)
def load_turkishrag(revision: str | None = None) -> RetrievalDataset:
    """Load TurkishRAGEvalRetrieval (54 passages, 58 questions; CC-BY-SA-4.0 license).

    This MTEB dataset ships JSONL files (``corpus.jsonl``/``queries.jsonl`` and
    ``qrels/test.jsonl``) instead of parquet; ``load_mteb_retrieval`` handles both
    layouts transparently.

    Args:
        revision: Optional dataset revision.

    Returns:
        The dataset.
    """
    return load_mteb_retrieval("mteb/turkish-rag-eval", TURKISHRAG_INFO, revision=revision)
