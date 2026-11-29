"""TürkRAG: Turkish-aware chunking, stemming and retrieval for RAG pipelines.

Submodules:
    turkrag.text: normalization, Turkish casing, tokenization, sentence splitting.
    turkrag.chunking: sentence-boundary-safe chunkers.
    turkrag.stem: pluggable stemmers (Snowball by default, Zemberek optional).
    turkrag.retrieval: stem-aware BM25, dense vector search and hybrid (RRF) retrieval.
    turkrag.integrations: LangChain and LlamaIndex adapters (optional extras).
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("turkrag")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0.0.0"

__all__ = ["__version__"]
