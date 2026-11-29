"""``turkrag-bench`` command-line interface.

Examples::

    turkrag-bench list
    turkrag-bench run                               # full grid from bench/configs/grid.yaml
    turkrag-bench run --models multilingual-e5-small --retrievers bm25,hybrid
    turkrag-bench run --limit-queries 50            # quick smoke run
    turkrag-bench leaderboard                       # rebuild bench/LEADERBOARD.md
"""

from __future__ import annotations

import argparse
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
    return parser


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

    from turkrag.bench.config import load_config  # noqa: PLC0415 - needs pyyaml
    from turkrag.bench.datasets import available_datasets  # noqa: PLC0415
    from turkrag.bench.leaderboard import write_leaderboard  # noqa: PLC0415

    if not args.config.exists():
        print(f"Config not found: {args.config} (run from the repository root?)", file=sys.stderr)
        return 2
    config = load_config(args.config)

    if args.command == "list":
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
        path = write_leaderboard(args.results, args.output, config.models)
        print(f"wrote {path}")
        return 0

    from turkrag.bench.runner import run_grid  # noqa: PLC0415 - heavy imports

    config = config.filter(
        datasets=_csv(args.datasets),
        stemmers=_csv(args.stemmers),
        retrievers=_csv(args.retrievers),
        models=_csv(args.models),
        chunkers=_csv(args.chunkers),
    )
    results = run_grid(config, args.output, limit_queries=args.limit_queries)
    print(f"{len(results)} results written to {args.output}")
    if not args.no_leaderboard:
        path = write_leaderboard(args.output, args.leaderboard, config.models)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
