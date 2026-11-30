"""Benchmark configuration: the experiment grid and embedding-model cards.

The grid lives in ``bench/configs/grid.yaml``; every embedding model is a single
YAML file in ``bench/configs/models/``. Adding a model to the benchmark means
adding one such file::

    name: multilingual-e5-small          # short name used in results
    model_id: intfloat/multilingual-e5-small
    query_prefix: "query: "              # optional, auto-detected for known families
    document_prefix: "passage: "
    license: MIT
    params_millions: 118
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "REMOTE_CODE_ENV",
    "BenchConfig",
    "ChunkerSpec",
    "ModelSpec",
    "load_config",
    "load_model_specs",
]

#: Environment variable that must be ``1`` before a model card may use ``trust_remote_code``.
REMOTE_CODE_ENV = "TURKRAG_ALLOW_REMOTE_CODE"


def _read_yaml(path: Path) -> Any:
    try:
        import yaml  # noqa: PLC0415 - optional dependency
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("Benchmarks need: pip install 'turkrag[bench]'") from exc
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass(frozen=True)
class ChunkerSpec:
    """A chunker configuration in the grid.

    Attributes:
        name: Registered chunker name, or ``"none"`` to index whole documents.
        params: Constructor arguments.
        label: Short label used in results; derived from the params if empty.
    """

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    label: str = ""

    @property
    def id(self) -> str:
        """Stable, filename-safe identifier."""
        if self.label:
            return self.label
        if not self.params:
            return self.name
        values = "-".join(str(v) for v in self.params.values())
        return f"{self.name}-{values}"


@dataclass(frozen=True)
class ModelSpec:
    """An embedding model card.

    Attributes:
        name: Short name used in results.
        model_id: Hugging Face id or local path.
        query_prefix: Query prefix; ``None`` = auto-detect for known families.
        document_prefix: Document prefix; ``None`` = auto-detect.
        batch_size: Encoding batch size.
        model_kwargs: Extra ``SentenceTransformer`` arguments.
        license: Model license (SPDX id).
        params_millions: Parameter count, for the leaderboard.
        notes: Free text.
    """

    name: str
    model_id: str
    query_prefix: str | None = None
    document_prefix: str | None = None
    batch_size: int = 32
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    license: str = ""
    params_millions: float | None = None
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any], source: str = "") -> ModelSpec:
        """Build a model card from a parsed YAML mapping.

        Args:
            data: Parsed YAML.
            source: File name for error messages.

        Returns:
            The model card.

        Raises:
            ValueError: On missing or unknown keys.
        """
        missing = {"name", "model_id"} - data.keys()
        if missing:
            raise ValueError(f"{source}: missing required keys {sorted(missing)}")
        unknown = data.keys() - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{source}: unknown keys {sorted(unknown)}")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", str(data["name"])):
            raise ValueError(f"{source}: name may only contain letters, digits, '.', '_', '-'")
        kwargs = data.get("model_kwargs") or {}
        if kwargs.get("trust_remote_code") and os.environ.get(REMOTE_CODE_ENV) != "1":
            # A model card can arrive in a pull request; never run its remote code silently.
            raise ValueError(
                f"{source}: trust_remote_code runs code downloaded from the model hub. "
                f"Review the model, then set {REMOTE_CODE_ENV}=1 to allow it."
            )
        return cls(**data)


@dataclass
class BenchConfig:
    """The full experiment grid.

    Attributes:
        datasets: Registered dataset names.
        chunkers: Chunker configurations.
        stemmers: Stemmer names (used by ``bm25`` and ``hybrid``).
        retrievers: Any of ``bm25``, ``vector``, ``hybrid``.
        models: Embedding models (used by ``vector`` and ``hybrid``).
        k: Evaluation depth (metrics are computed at 5 and 10).
    """

    datasets: list[str]
    chunkers: list[ChunkerSpec]
    stemmers: list[str]
    retrievers: list[str]
    models: list[ModelSpec]
    k: int = 10

    def retriever_steps(
        self, stemmers: Sequence[str]
    ) -> Iterator[tuple[str, str, ModelSpec | None]]:
        """Iterate the index builds and hybrid combinations for one chunker.

        Hybrid needs both component indexes even when only hybrid is selected.
        A step produces a result when its retriever is in ``self.retrievers``.

        Args:
            stemmers: Configured stemmers for a preview, or available stemmers
                after the runner checks optional dependencies.

        Yields:
            Retriever name, stemmer name (``"-"`` for vector), and model card
            (``None`` for BM25), in execution order.
        """
        if "bm25" in self.retrievers or "hybrid" in self.retrievers:
            for name in stemmers:
                yield "bm25", name, None
        if "vector" in self.retrievers or "hybrid" in self.retrievers:
            for model in self.models:
                yield "vector", "-", model
        if "hybrid" in self.retrievers:
            # Hybrid pairs the cached indexes, keyed by stemmer and model name.
            models_by_name = {model.name: model for model in self.models}
            for name in dict.fromkeys(stemmers):
                for model in models_by_name.values():
                    yield "hybrid", name, model

    def filter(
        self,
        datasets: list[str] | None = None,
        stemmers: list[str] | None = None,
        retrievers: list[str] | None = None,
        models: list[str] | None = None,
        chunkers: list[str] | None = None,
    ) -> BenchConfig:
        """Return a copy restricted to the given names (``None`` keeps everything).

        Args:
            datasets: Dataset names to keep.
            stemmers: Stemmer names to keep.
            retrievers: Retriever names to keep.
            models: Model names to keep.
            chunkers: Chunker ids to keep.

        Returns:
            The filtered configuration.
        """

        def keep(values: list[str], wanted: list[str] | None) -> list[str]:
            return [v for v in values if wanted is None or v in wanted]

        return BenchConfig(
            datasets=keep(self.datasets, datasets),
            chunkers=[c for c in self.chunkers if chunkers is None or c.id in chunkers],
            stemmers=keep(self.stemmers, stemmers),
            retrievers=keep(self.retrievers, retrievers),
            models=[m for m in self.models if models is None or m.name in models],
            k=self.k,
        )


def load_model_specs(directory: str | Path) -> list[ModelSpec]:
    """Load every ``*.yaml`` / ``*.yml`` model card in ``directory``.

    Args:
        directory: Folder with one YAML file per model.

    Returns:
        Model cards sorted by name.

    Raises:
        ValueError: If two cards share a name.
    """
    directory = Path(directory)
    specs = []
    for path in sorted([*directory.glob("*.yaml"), *directory.glob("*.yml")]):
        specs.append(ModelSpec.from_dict(_read_yaml(path) or {}, source=path.name))
    names = [s.name for s in specs]
    duplicates = {n for n in names if names.count(n) > 1}
    if duplicates:
        raise ValueError(f"Duplicate model names: {sorted(duplicates)}")
    return sorted(specs, key=lambda s: s.name)


def load_config(path: str | Path) -> BenchConfig:
    """Load the grid YAML and the model cards it points to.

    Args:
        path: Path to ``grid.yaml``. ``models_dir`` inside it is resolved
            relative to this file (default ``models``).

    Returns:
        The benchmark configuration.
    """
    path = Path(path)
    data = _read_yaml(path) or {}
    models_dir = path.parent / data.get("models_dir", "models")
    chunkers = [
        ChunkerSpec(
            name=c["name"],
            params=dict(c.get("params") or {}),
            label=c.get("label", ""),
        )
        for c in data.get("chunkers", [{"name": "none"}])
    ]
    return BenchConfig(
        datasets=list(data.get("datasets", ["turhistquad"])),
        chunkers=chunkers,
        stemmers=list(data.get("stemmers", ["snowball"])),
        retrievers=list(data.get("retrievers", ["bm25", "vector", "hybrid"])),
        models=load_model_specs(models_dir) if models_dir.exists() else [],
        k=int(data.get("k", 10)),
    )
