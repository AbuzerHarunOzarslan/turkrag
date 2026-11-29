"""Tests for turkrag.bench.stats and the ``turkrag-bench compare`` command."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from turkrag.bench.cli import main
from turkrag.bench.leaderboard import render_leaderboard
from turkrag.bench.stats import bootstrap_ci, holm, paired_bootstrap


def _scores(values: list[float]) -> dict[str, float]:
    return {f"q{i}": v for i, v in enumerate(values)}


def test_identical_systems_are_not_different() -> None:
    a = _scores([0.1, 0.5, 0.9, 0.3] * 25)
    res = paired_bootstrap(a, dict(a))
    assert res.diff == 0
    assert res.ci_low == res.ci_high == 0
    assert res.p_value == 1.0
    assert not res.significant


def test_clear_improvement_is_significant() -> None:
    rng = np.random.default_rng(1)
    base = rng.uniform(0, 1, 500)
    a = _scores(list(np.clip(base + 0.1, 0, 1)))
    b = _scores(list(base))
    res = paired_bootstrap(a, b, n_resamples=2000)
    assert res.diff > 0.05
    assert res.ci_low > 0
    assert res.p_value < 0.01
    assert res.significant
    # swapping the systems flips the sign but not the conclusion
    rev = paired_bootstrap(b, a, n_resamples=2000)
    assert rev.diff == pytest.approx(-res.diff)
    assert rev.p_value == pytest.approx(res.p_value)


def test_noise_is_not_significant() -> None:
    rng = np.random.default_rng(2)
    a = _scores(list(rng.uniform(0, 1, 300)))
    b = _scores(list(rng.uniform(0, 1, 300)))
    res = paired_bootstrap(a, b, n_resamples=2000)
    assert res.ci_low < 0 < res.ci_high
    assert res.p_value > 0.05


def test_pairing_matters() -> None:
    # B is always 0.01 below A on every query: a tiny but perfectly consistent gain.
    rng = np.random.default_rng(3)
    base = rng.uniform(0.2, 0.8, 200)
    res = paired_bootstrap(_scores(list(base + 0.01)), _scores(list(base)), n_resamples=2000)
    assert res.diff == pytest.approx(0.01)
    assert res.significant


def test_results_are_reproducible() -> None:
    rng = np.random.default_rng(4)
    a = _scores(list(rng.uniform(0, 1, 100)))
    b = _scores(list(rng.uniform(0, 1, 100)))
    assert paired_bootstrap(a, b, seed=7) == paired_bootstrap(a, b, seed=7)
    assert bootstrap_ci(a, seed=7) == bootstrap_ci(a, seed=7)


def test_query_order_does_not_matter() -> None:
    a = _scores([0.0, 1.0, 0.5, 0.2, 0.9])
    b = _scores([0.1, 0.8, 0.5, 0.3, 0.4])
    shuffled = dict(reversed(list(a.items())))
    assert paired_bootstrap(a, b, n_resamples=500) == paired_bootstrap(shuffled, b, n_resamples=500)


def test_mismatched_queries_raise() -> None:
    with pytest.raises(ValueError, match="same queries"):
        paired_bootstrap({"q1": 1.0}, {"q2": 1.0})
    with pytest.raises(ValueError, match="no queries"):
        paired_bootstrap({}, {})
    with pytest.raises(ValueError, match="n_resamples"):
        paired_bootstrap({"q": 1.0}, {"q": 0.0}, n_resamples=0)
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_ci([1.0], confidence=1.5)
    with pytest.raises(ValueError, match="empty"):
        bootstrap_ci([])


def test_bootstrap_ci_contains_mean() -> None:
    values = list(np.random.default_rng(5).uniform(0, 1, 400))
    low, high = bootstrap_ci(values, n_resamples=2000)
    assert low < float(np.mean(values)) < high
    assert high - low < 0.1


def test_holm() -> None:
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert holm([0.5]) == [0.5]
    assert holm([0.9, 0.8]) == [1.0, 1.0]
    assert holm([0.2, 0.01, 0.3]) == [0.4, 0.03, 0.4]
    assert holm([]) == []


# ------------------------------------------------------------------ CLI


def _write_result(path: Path, name: str, scores: dict[str, float]) -> None:
    data = {
        "dataset": "toy",
        "chunker": "none",
        "retriever": name,
        "stemmer": "-",
        "model": "-",
        "metrics": {
            "ndcg@10": sum(scores.values()) / len(scores),
            "mrr@10": 0.0,
            "recall@5": 0.0,
            "recall@10": 0.0,
        },
        "index_seconds": 0.0,
        "query_ms_mean": 0.0,
        "query_ms_p95": 0.0,
        "n_chunks": 1,
        "n_queries": len(scores),
        "per_query": {"ndcg@10": scores},
    }
    (path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def test_cli_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(6)
    base = rng.uniform(0, 0.8, 200)
    _write_result(tmp_path, "good", _scores(list(base + 0.2)))
    _write_result(tmp_path, "bad", _scores(list(base)))

    assert main(["compare", "good", "bad", "--results", str(tmp_path), "--resamples", "500"]) == 0
    out = capsys.readouterr().out
    assert "A - B       : +0.2000" in out
    assert "(significant at 5%)" in out

    assert main(["compare", str(tmp_path / "bad.json"), "good.json", "--results", str(tmp_path),
                 "--resamples", "500", "--json"]) == 0  # fmt: skip
    res = json.loads(capsys.readouterr().out)
    assert res["a"] == "bad"
    assert res["diff"] == pytest.approx(-0.2)
    assert res["significant"] is True


def test_cli_compare_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_result(tmp_path, "a", _scores([1.0, 0.0]))
    _write_result(tmp_path, "b", {"x": 1.0, "y": 0.0})
    assert main(["compare", "a", "missing", "--results", str(tmp_path)]) == 2
    assert main(["compare", "a", "b", "--results", str(tmp_path)]) == 2
    assert main(["compare", "a", "b", "--results", str(tmp_path), "--metric", "mrr@10"]) == 2
    err = capsys.readouterr().err
    assert "result not found" in err
    assert "same queries" in err
    assert "no per-query mrr@10" in err


def test_leaderboard_ci_column(tmp_path: Path) -> None:
    rows = [
        {"dataset": "toy", "chunker": "none", "retriever": "bm25", "stemmer": "-",
         "model": "-", "n_queries": 3, "index_seconds": 0.0, "query_ms_mean": 0.0,
         "metrics": {"ndcg@10": 0.5, "mrr@10": 0.5, "recall@5": 0.5},
         "per_query": {"ndcg@10": {"q1": 0.0, "q2": 0.5, "q3": 1.0}}},
        {"dataset": "toy", "chunker": "none", "retriever": "vector", "stemmer": "-",
         "model": "-", "n_queries": 3, "index_seconds": 0.0, "query_ms_mean": 0.0,
         "metrics": {"ndcg@10": 0.4, "mrr@10": 0.4, "recall@5": 0.4}},
    ]  # fmt: skip
    md = render_leaderboard(rows)
    bm25_line = next(line for line in md.splitlines() if "| bm25 |" in line)
    vector_line = next(line for line in md.splitlines() if "| vector |" in line)
    assert "0.000–1.000" in bm25_line
    assert "| – |" in vector_line  # old results without per-query scores
