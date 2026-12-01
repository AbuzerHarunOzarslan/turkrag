"""Semantic chunker driven by sentence embedding similarity."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from turkrag.chunking.base import Chunk, Chunker, _check_positive, register_chunker
from turkrag.text.sentences import SentenceSplitter

if TYPE_CHECKING:
    from turkrag.retrieval.embeddings import Embedder

__all__ = ["SemanticChunker"]


@register_chunker("semantic")
class SemanticChunker(Chunker):
    """Start a new chunk when consecutive sentences drift apart in meaning.

    Every sentence is embedded once with ``embedder.embed_documents``. Cosine
    similarity is computed between neighbouring sentence vectors; a new chunk
    starts where it falls below ``threshold``. Sentences are never cut.

    Args:
        embedder: Any object with ``embed_documents`` and ``embed_query``.
        threshold: Minimum cosine similarity to keep two sentences together.
        max_chars: Optional maximum chunk length in characters. A new chunk also
            starts when adding the next sentence would exceed this limit.
        splitter: Custom sentence splitter.

    Examples:
        >>> class FakeEmbedder:
        ...     def embed_documents(self, texts):
        ...         vectors = []
        ...         for text in texts:
        ...             lowered = text.lower()
        ...             hit = float(lowered.count("cümle"))
        ...             miss = float(lowered.count("farklı"))
        ...             vectors.append([hit, miss])
        ...         return vectors
        ...     def embed_query(self, text):
        ...         return [0.0, 0.0]
        >>> text = "Cümle bir. Cümle iki. Tamamen farklı konu."
        >>> len(SemanticChunker(FakeEmbedder(), 0.5).split(text))
        2
    """

    def __init__(
        self,
        embedder: Embedder,
        threshold: float = 0.5,
        *,
        max_chars: int | None = None,
        splitter: SentenceSplitter | None = None,
    ) -> None:
        super().__init__(splitter)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be between 0 and 1, got {threshold}")
        if max_chars is not None:
            _check_positive("max_chars", max_chars)
        self.embedder = embedder
        self.threshold = threshold
        self.max_chars = max_chars

    def chunk(self, text: str) -> list[Chunk]:
        """Split ``text`` where neighbouring sentence embeddings diverge."""
        spans = list(self.splitter.spans(text))
        if not spans:
            return []
        vectors = np.asarray(
            self.embedder.embed_documents([text[start:end] for start, end in spans]),
            dtype=np.float64,
        )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        unit = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)
        similarities = np.sum(unit[:-1] * unit[1:], axis=1) if len(unit) > 1 else np.array([])

        groups: list[list[tuple[int, int]]] = [[spans[0]]]
        for index, similarity in enumerate(similarities):
            next_span = spans[index + 1]
            exceeds_limit = (
                self.max_chars is not None and next_span[1] - groups[-1][0][0] > self.max_chars
            )
            if similarity < self.threshold or exceeds_limit:
                groups.append([])
            groups[-1].append(next_span)
        return self._make_chunks(text, groups, "semantic")

    def __repr__(self) -> str:
        return f"SemanticChunker(threshold={self.threshold}, max_chars={self.max_chars})"
