"""``turkrag-bench`` command-line interface.

Examples::

    turkrag-bench list
    turkrag-bench run                               # full grid from bench/configs/grid.yaml
    turkrag-bench run --dry-run                     # preview the configured cells
    turkrag-bench run --models multilingual-e5-small --retrievers bm25,hybrid
    turkrag-bench run --limit-queries 50            # quick smoke run
    turkrag-bench leaderboard                       # rebuild bench/LEADERBOARD.md
    turkrag-bench compare A B                       # paired bootstrap test of two results
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

__all__ = ["main"]

DEFAULT_CONFIG = Path("bench/configs/grid.yaml")
DEFAULT_RESULTS = Path("bench/results")
DEFAULT_LEADERBOARD = Path("bench/LEADERBOARD.md")


def _csv(value: str | None) -> list[str] | None:
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="turkrag-bench",
        description="End-to-end Turkish retrieval benchmark "
        "(chunker x stemmer x retriever x embedding model).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="grid YAML")

    run = sub.add_parser("run", parents=[common], help="run the grid and write results")
    run.add_argument(
        "--dry-run", action="store_true", help="list cells without loading data or models"
    )
    run.add_argument("--output", type=Path, default=DEFAULT_RESULTS, help="results folder")
    run.add_argument("--leaderboard", type=Path, default=DEFAULT_LEADERBOARD)
    run.add_argument("--no-leaderboard", action="store_true", help="do not rebuild it")
    run.add_argument("--datasets", help="comma-separated subset")
    run.add_argument("--chunkers", help="comma-separated chunker ids")
    run.add_argument("--stemmers", help="comma-separated subset")
    run.add_argument("--retrievers", help="comma-separated subset of bm25,vector,hybrid")
    run.add_argument("--models", help="comma-separated model names (YAML 'name')")
    run.add_argument("--limit-queries", type=int, help="evaluate only the first N queries")

    board = sub.add_parser("leaderboard", parents=[common], help="rebuild LEADERBOARD.md")
    board.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    board.add_argument("--output", type=Path, default=DEFAULT_LEADERBOARD)

    sub.add_parser("list", parents=[common], help="show datasets, grid and models")

    cmp_ = sub.add_parser(
        "compare",
        help="paired bootstrap test: is result A better than result B?",
        description="A and B are result JSON files, or their names (with or without "
        ".json) inside --results, e.g. turhistquad__none__bm25__snowball__-.",
    )
    cmp_.add_argument("a", help="result A")
    cmp_.add_argument("b", help="result B")
    cmp_.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    cmp_.add_argument("--metric", default="ndcg@10", help="ndcg@10, mrr@10 or recall@5")
    cmp_.add_argument("--resamples", type=int, default=10_000)
    cmp_.add_argument("--seed", type=int, default=None, help="random seed (fixed by default)")
    cmp_.add_argument("--confidence", type=float, default=0.95)
    cmp_.add_argument("--json", action="store_true", help="print machine-readable JSON")
    return parser


def _resolve_result(name: str, results_dir: Path) -> Path:
    path = Path(name)
    if path.is_file():
        return path
    candidate = results_dir / (name if name.endswith(".json") else f"{name}.json")
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"result not found: {name} (looked in {results_dir})")


def _compare(args: argparse.Namespace) -> int:
    from turkrag.bench.stats import DEFAULT_SEED, paired_bootstrap  # noqa: PLC0415

    try:
        paths = [_resolve_result(n, args.results) for n in (args.a, args.b)]
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 2
    data = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    scores = []
    for path, d in zip(paths, data, strict=True):
        per_query = d.get("per_query", {}).get(args.metric)
        if not per_query:
            print(
                f"{path.name} has no per-query {args.metric} scores; re-run turkrag-bench run",
                file=sys.stderr,
            )
            return 2
        scores.append(per_query)
    try:
        res = paired_bootstrap(
            scores[0],
            scores[1],
            n_resamples=args.resamples,
            seed=DEFAULT_SEED if args.seed is None else args.seed,
            confidence=args.confidence,
        )
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    if args.json:
        out = {"a": paths[0].stem, "b": paths[1].stem, "metric": args.metric}
        out |= {k: getattr(res, k) for k in res.__dataclass_fields__}
        out["significant"] = res.significant
        print(json.dumps(out, indent=2))
        return 0
    pct = round(res.confidence * 100)
    verdict = "significant" if res.significant else "not significant"
    print(f"metric      : {args.metric}  ({res.n} queries, {res.n_resamples} resamples)")
    print(f"A           : {res.mean_a:.4f}  {paths[0].stem}")
    print(f"B           : {res.mean_b:.4f}  {paths[1].stem}")
    print(f"A - B       : {res.diff:+.4f}  {pct}% CI [{res.ci_low:+.4f}, {res.ci_high:+.4f}]")
    print(f"p-value     : {res.p_value:.4f}  ({verdict} at {100 - pct}%)")
    return 0


def _quiet_third_party() -> None:
    """Silence download/progress chatter from Hugging Face, httpx and Zemberek."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for name in ("httpx", "httpx2", "huggingface_hub", "sentence_transformers", "zemberek"):
        logging.getLogger(name).setLevel(logging.WARNING)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``turkrag-bench``.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    args = _build_parser().parse_args(argv)
    _quiet_third_party()
    if args.command == "compare":
        return _compare(args)

    from turkrag.bench.config import load_config  # noqa: PLC0415 - needs pyyaml

    if not args.config.exists():
        print(f"Config not found: {args.config} (run from the repository root?)", file=sys.stderr)
        return 2
    config = load_config(args.config)

    if args.command == "list":
        from turkrag.bench.datasets import available_datasets  # noqa: PLC0415

        print("datasets :", ", ".join(available_datasets()))
        print("grid     :", ", ".join(config.datasets))
        print("chunkers :", ", ".join(c.id for c in config.chunkers))
        print("stemmers :", ", ".join(config.stemmers))
        print("retrievers:", ", ".join(config.retrievers))
        print("models   :")
        for m in config.models:
            print(f"  - {m.name:<32} {m.model_id} ({m.license or 'license?'})")
        return 0

    if args.command == "leaderboard":
        from turkrag.bench.leaderboard import write_leaderboard  # noqa: PLC0415

        path = write_leaderboard(args.results, args.output, config.models)
        print(f"wrote {path}")
        return 0

    config = config.filter(
        datasets=_csv(args.datasets),
        stemmers=_csv(args.stemmers),
        retrievers=_csv(args.retrievers),
        models=_csv(args.models),
        chunkers=_csv(args.chunkers),
    )
    if args.dry_run:
        for dataset in config.datasets:
            for chunker in config.chunkers:
                for kind, stemmer, model in config.retriever_steps(config.stemmers):
                    if kind in config.retrievers:
                        print(
                            f"dataset={dataset} chunker={chunker.id} retriever={kind} "
                            f"stemmer={stemmer} model={model.name if model else '-'}"
                        )
        return 0

    from turkrag.bench.runner import run_grid  # noqa: PLC0415 - heavy imports

    results = run_grid(config, args.output, limit_queries=args.limit_queries)
    print(f"{len(results)} results written to {args.output}")
    if not args.no_leaderboard:
        from turkrag.bench.leaderboard import write_leaderboard  # noqa: PLC0415

        path = write_leaderboard(args.output, args.leaderboard, config.models)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
