import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("yaml")

from turkrag.bench.cli import main
from turkrag.bench.config import BenchConfig, ChunkerSpec, ModelSpec, load_config
from turkrag.bench.datasets import DatasetInfo, RetrievalDataset, load_dataset
from turkrag.bench.leaderboard import load_results, render_leaderboard
from turkrag.bench.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from turkrag.bench.runner import evaluate, run_grid
from turkrag.retrieval import BM25Retriever

from ..retrieval.conftest import TrigramEmbedder

REPO = Path(__file__).resolve().parents[2]

# ------------------------------------------------------------------ metrics


def test_recall() -> None:
    assert recall_at_k(["a", "b", "c"], {"a": 1, "c": 1}, 2) == 0.5
    assert recall_at_k(["a"], {}, 5) == 0.0
    assert recall_at_k(["a"], {"a": 0}, 5) == 0.0


def test_mrr() -> None:
    assert mrr_at_k(["x", "a"], {"a": 1}, 10) == 0.5
    assert mrr_at_k(["x", "a"], {"a": 1}, 1) == 0.0


def test_ndcg() -> None:
    assert ndcg_at_k(["a", "b"], {"a": 1, "b": 1}, 10) == pytest.approx(1.0)
    # one relevant at rank 2 out of two relevant documents
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["x", "a"], {"a": 1, "b": 1}, 10) == pytest.approx(expected)
    assert ndcg_at_k(["x"], {"a": 2}, 10) == 0.0


# ------------------------------------------------------------------ dataset


def _toy_dataset() -> RetrievalDataset:
    corpus = {
        "d1": "Kızılırmak Türkiye'nin en uzun nehridir. Uzunluğu 1355 km'dir.",
        "d2": "Ankara Türkiye'nin başkentidir. 1923'te başkent oldu.",
        "d3": "Van Gölü Türkiye'nin en büyük gölüdür.",
        "d4": "Kitaplarımızdan birini kaybettik.",
    }
    queries = {
        "q1": "En uzun nehir hangisi?",
        "q2": "Türkiye'nin başkenti neresi?",
        "q3": "Kitap kayboldu mu?",
        "q4": "Yok sayılan sorgu",
    }
    qrels = {"q1": {"d1": 1}, "q2": {"d2": 1}, "q3": {"d4": 1}, "q4": {"missing": 1}}
    return RetrievalDataset(DatasetInfo("toy", "local", "MIT"), corpus, queries, qrels)


def test_dataset_drops_queries_without_relevant_docs() -> None:
    ds = _toy_dataset()
    assert set(ds.queries) == {"q1", "q2", "q3"}
    assert ds.stats()["n_queries"] == 3
    assert set(ds.limit(2).queries) == {"q1", "q2"}
    assert ds.limit(None) is ds


def test_evaluate_maps_chunks_to_documents() -> None:
    ds = _toy_dataset()
    texts = [
        "Kızılırmak en uzun nehir.",
        "Uzunluğu 1355 km.",
        "Türkiye başkenti.",
        "Kitap kayboldu.",
    ]
    ids = ["d1", "d1", "d2", "d4"]
    metrics, latencies, per_query = evaluate(BM25Retriever(texts), ids, ds, k=10)
    assert metrics["recall@10"] == pytest.approx(1.0)
    assert len(latencies) == 3
    assert set(per_query) == {"ndcg@10", "mrr@10", "recall@5"}
    assert set(per_query["ndcg@10"]) == set(ds.queries)
    mean = sum(per_query["ndcg@10"].values()) / len(ds.queries)
    assert mean == pytest.approx(metrics["ndcg@10"], abs=1e-3)


# ------------------------------------------------------------------ config


def test_repository_config_is_valid() -> None:
    config = load_config(REPO / "bench" / "configs" / "grid.yaml")
    assert "turhistquad" in config.datasets
    assert "scidocs-tr" in config.datasets
    assert {"bm25", "vector", "hybrid"} == set(config.retrievers)
    assert config.models, "at least one model card"
    for model in config.models:
        assert model.license, f"{model.name} needs a license"
    assert len({c.id for c in config.chunkers}) == len(config.chunkers)


def test_model_spec_validation() -> None:
    with pytest.raises(ValueError, match="missing"):
        ModelSpec.from_dict({"name": "x"})
    with pytest.raises(ValueError, match="unknown"):
        ModelSpec.from_dict({"name": "x", "model_id": "y", "colour": "red"})
    with pytest.raises(ValueError, match="name may only"):
        ModelSpec.from_dict({"name": "a b", "model_id": "y"})


def test_model_card_remote_code_needs_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    card = {"name": "x", "model_id": "y", "model_kwargs": {"trust_remote_code": True}}
    monkeypatch.delenv("TURKRAG_ALLOW_REMOTE_CODE", raising=False)
    with pytest.raises(ValueError, match="TURKRAG_ALLOW_REMOTE_CODE=1"):
        ModelSpec.from_dict(card)
    monkeypatch.setenv("TURKRAG_ALLOW_REMOTE_CODE", "1")
    assert ModelSpec.from_dict(card).model_kwargs == {"trust_remote_code": True}
    # other kwargs need no opt-in
    monkeypatch.delenv("TURKRAG_ALLOW_REMOTE_CODE")
    assert ModelSpec.from_dict({"name": "x", "model_id": "y", "model_kwargs": {"device": "cpu"}})


def test_chunker_spec_id() -> None:
    assert ChunkerSpec("none").id == "none"
    assert ChunkerSpec("sentence", {"max_chars": 300, "overlap_sentences": 1}).id == (
        "sentence-300-1"
    )
    assert ChunkerSpec("sentence", {"max_chars": 1}, label="custom").id == "custom"


# ------------------------------------------------------------------ runner + leaderboard


def _toy_config() -> BenchConfig:
    return BenchConfig(
        datasets=["toy"],
        chunkers=[ChunkerSpec("none"), ChunkerSpec("sentence", {"max_chars": 50})],
        stemmers=["none", "snowball"],
        retrievers=["bm25", "vector", "hybrid"],
        models=[ModelSpec(name="trigram", model_id="fake", license="MIT", params_millions=0.1)],
    )


def test_run_grid_and_leaderboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _toy_config()
    results = run_grid(
        config,
        tmp_path,
        log=lambda _msg: None,
        embedder_factory=lambda _spec: TrigramEmbedder(),
        dataset_loader=lambda _name: _toy_dataset(),
    )
    # per chunker: 2 bm25 + 1 vector + 2 hybrid
    assert len(results) == 2 * 5
    monkeypatch.setattr("turkrag.bench.config.load_config", lambda _path: config)
    config_path = REPO / "bench" / "configs" / "grid.yaml"
    assert main(["run", "--dry-run", "--config", str(config_path)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"dataset={r.dataset} chunker={r.chunker} retriever={r.retriever} "
        f"stemmer={r.stemmer} model={r.model}"
        for r in results
    ]
    files = sorted(tmp_path.glob("*.json"))
    assert len(files) == 10
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert set(data["metrics"]) == {"recall@5", "recall@10", "mrr@10", "ndcg@10"}
    assert "platform" in data["environment"]
    assert set(data["per_query"]["ndcg@10"]) == set(_toy_dataset().queries)
    raw = files[0].read_bytes()
    assert b"\r" not in raw
    assert raw.count(b"\n") < 40  # per-query scores: one line per metric

    loaded = load_results(tmp_path)
    md = render_leaderboard(loaded, config.models)
    assert md.startswith("# TürkRAG Leaderboard")
    assert "| hybrid |" in md
    assert "## Modeller / Models" in md
    assert "%95 GA / 95% CI" in md
    assert "trigram" in md
    # sorted by nDCG@10
    scores = [float(line.split("|")[6]) for line in md.splitlines() if line.startswith("| 1 ")]
    assert scores


def test_cli_list_and_leaderboard(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = REPO / "bench" / "configs" / "grid.yaml"
    assert main(["list", "--config", str(config)]) == 0
    assert "turhistquad" in capsys.readouterr().out
    out = tmp_path / "LB.md"
    assert main(["leaderboard", "--config", str(config), "--results", str(tmp_path),
                 "--output", str(out)]) == 0  # fmt: skip
    assert out.read_text(encoding="utf-8").startswith("# TürkRAG Leaderboard")


def test_leaderboard_bm25_pivot() -> None:
    def result(
        dataset: str, stemmer: str, chunker: str, score: float, retriever: str = "bm25"
    ) -> dict:
        return {
            "dataset": dataset,
            "retriever": retriever,
            "stemmer": stemmer,
            "chunker": chunker,
            "model": "-",
            "index_seconds": 0.0,
            "query_ms_mean": 0.0,
            "metrics": {"ndcg@10": score, "mrr@10": score, "recall@5": score},
        }

    results = [
        result("first", "snowball", "sentence", 0.75),
        result("first", "none", "none", 0.0),
        result("first", "snowball", "none", 0.25),
        result("first", "snowball", "sentence", 0.5),
        result("first", "vector-only", "vector-only", 0.99, "vector"),
        result("second", "none", "none", 0.125),
    ]
    markdown = render_leaderboard(iter(results))
    first, second = markdown.split("## second")
    pivot = first.split("**BM25:")[1].split("**En iyi")[0]
    assert "| Stemmer | none | sentence |" in pivot
    assert "|---|---:|---:|" in pivot
    assert "| none | 0.0000 | – |" in pivot
    assert "| snowball | 0.2500 | 0.7500 |" in pivot
    assert "vector-only" not in pivot
    assert "| none | 0.1250 |" in second
    assert "snowball" not in second
    assert markdown == render_leaderboard(reversed(results))


def test_leaderboard_omits_bm25_pivot_without_bm25() -> None:
    assert "**BM25:" not in render_leaderboard([])
    markdown = render_leaderboard(
        [
            {
                "dataset": "toy",
                "retriever": "vector",
                "stemmer": "none",
                "chunker": "none",
                "model": "trigram",
                "index_seconds": 0.0,
                "query_ms_mean": 0.0,
                "metrics": {"ndcg@10": 0.5, "mrr@10": 0.5, "recall@5": 0.5},
            }
        ]
    )
    assert "**BM25:" not in markdown
    assert "| vector |" in markdown


def test_cli_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "turkrag.bench.runner", None)
    args = [
        "run",
        "--dry-run",
        "--config", str(REPO / "bench" / "configs" / "grid.yaml"),
        "--datasets", "turhistquad",
        "--chunkers", "none",
        "--stemmers", "snowball",
        "--retrievers", "bm25,hybrid",
        "--models", "multilingual-e5-small",
    ]  # fmt: skip
    assert main(args) == 0
    assert capsys.readouterr().out.splitlines() == [
        "dataset=turhistquad chunker=none retriever=bm25 stemmer=snowball model=-",
        "dataset=turhistquad chunker=none retriever=hybrid stemmer=snowball "
        "model=multilingual-e5-small",
    ]
    assert list(tmp_path.iterdir()) == []


def test_cli_missing_config(tmp_path: Path) -> None:
    assert main(["list", "--config", str(tmp_path / "nope.yaml")]) == 2


def test_scidocs_tr_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = {
        "corpus/corpus-00000.parquet": [{"_id": "a", "title": "Title", "text": "Özet"}],
        "corpus/corpus-00001.parquet": [{"_id": "b", "text": "Diğer"}],
        "queries/queries-00000.parquet": [{"_id": "q", "text": "Başlık"}],
        "data/test-00000.parquet": [
            {"query-id": "q", "corpus-id": "a", "score": 1.0},
            {"query-id": "q", "corpus-id": "b", "score": 0.0},
        ],
    }
    pinned = "b78658b59f113f65963e070d3f05303bc4faa518"

    def files(repo, *, repo_type, revision):
        assert repo == "trmteb/scidocs-tr"
        assert repo_type == "dataset"
        assert revision == pinned
        return [*rows, "data/train-00000.parquet"]

    def download(repo, path, **kwargs):
        assert repo == "trmteb/scidocs-tr"
        assert kwargs["revision"] == pinned
        return path

    hub = SimpleNamespace(
        HfApi=lambda: SimpleNamespace(list_repo_files=files), hf_hub_download=download
    )
    parquet = SimpleNamespace(read_table=lambda path: SimpleNamespace(to_pylist=lambda: rows[path]))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "pyarrow", SimpleNamespace(parquet=parquet))
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", parquet)
    ds = load_dataset("scidocs-tr")
    assert ds.corpus == {"a": "Title Özet", "b": "Diğer"}
    assert ds.queries == {"q": "Başlık"}
    assert ds.qrels == {"q": {"a": 1}}
