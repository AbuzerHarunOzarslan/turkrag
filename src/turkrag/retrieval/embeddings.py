"""Embedding model abstraction and the sentence-transformers backend."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "Embedder",
    "EmbedderLike",
    "SentenceTransformerEmbedder",
    "get_embedder",
    "known_prefixes",
]

FloatArray = np.ndarray[Any, np.dtype[np.float32]]


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns texts into vectors.

    Implement these two methods to plug in any embedding backend (an API, ONNX,
    a fine-tuned model...). Returned arrays have shape ``(n, dim)`` and ``(dim,)``.
    """

    def embed_documents(self, texts: Sequence[str]) -> FloatArray:
        """Embed documents (passages) into a ``(len(texts), dim)`` array."""
        ...

    def embed_query(self, text: str) -> FloatArray:
        """Embed a single query into a ``(dim,)`` array."""
        ...


# Instruction prefixes some model families were trained with. Missing them
# silently costs several points of recall.
_PREFIXES: list[tuple[str, str, str]] = [
    # (substring of the model name, query prefix, document prefix)
    ("multilingual-e5", "query: ", "passage: "),
    ("/e5-", "query: ", "passage: "),
    ("bge-m3", "", ""),
    ("bge-", "Represent this sentence for searching relevant passages: ", ""),
    ("nomic-embed", "search_query: ", "search_document: "),
]


def known_prefixes(model_name: str) -> tuple[str, str]:
    """Return the ``(query_prefix, document_prefix)`` a model expects.

    Args:
        model_name: Hugging Face model id.

    Returns:
        The prefixes, or ``("", "")`` for unknown models.

    Examples:
        >>> known_prefixes("intfloat/multilingual-e5-small")
        ('query: ', 'passage: ')
    """
    lowered = model_name.lower()
    for needle, query_prefix, doc_prefix in _PREFIXES:
        if needle in lowered:
            return query_prefix, doc_prefix
    return "", ""


class SentenceTransformerEmbedder:
    """Embed texts with a ``sentence-transformers`` model.

    Requires ``pip install "turkrag[vector]"``. Vectors are L2-normalized, so the
    dot product equals cosine similarity.

    Args:
        model_name: Hugging Face model id or local path.
        query_prefix: Text prepended to queries. ``None`` picks a known prefix
            for the model family (e.g. ``"query: "`` for E5).
        document_prefix: Text prepended to documents. ``None`` = auto, as above.
        batch_size: Encoding batch size.
        device: ``"cpu"``, ``"cuda"``... ``None`` lets sentence-transformers decide.
        model_kwargs: Extra arguments for ``SentenceTransformer(...)``, e.g.
            ``{"trust_remote_code": True}``.
    """

    def __init__(
        self,
        model_name: str,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        batch_size: int = 32,
        device: str | None = None,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "Vector search needs the optional dependency: pip install 'turkrag[vector]'"
            ) from exc
        auto_query, auto_doc = known_prefixes(model_name)
        self.model_name = model_name
        self.query_prefix = auto_query if query_prefix is None else query_prefix
        self.document_prefix = auto_doc if document_prefix is None else document_prefix
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device, **(model_kwargs or {}))

    def _encode(self, texts: list[str]) -> FloatArray:
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> FloatArray:
        """Embed documents with the document prefix.

        Args:
            texts: Documents.

        Returns:
            Array of shape ``(len(texts), dim)``.
        """
        return self._encode([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> FloatArray:
        """Embed one query with the query prefix.

        Args:
            text: Query.

        Returns:
            Array of shape ``(dim,)``.
        """
        vector: FloatArray = self._encode([self.query_prefix + text])[0]
        return vector

    def embed_queries(self, texts: Sequence[str]) -> FloatArray:
        """Embed several queries in one batch.

        Args:
            texts: Queries.

        Returns:
            Array of shape ``(len(texts), dim)``.
        """
        return self._encode([self.query_prefix + t for t in texts])

    def __repr__(self) -> str:
        return f"SentenceTransformerEmbedder({self.model_name!r})"


EmbedderLike = str | Embedder


def get_embedder(embedding_model: EmbedderLike, **kwargs: Any) -> Embedder:
    """Resolve a model name or an :class:`Embedder` instance.

    Args:
        embedding_model: Hugging Face model id or an object implementing
            :class:`Embedder`.
        **kwargs: Arguments for :class:`SentenceTransformerEmbedder` when a
            name is given.

    Returns:
        An embedder.
    """
    if isinstance(embedding_model, str):
        return SentenceTransformerEmbedder(embedding_model, **kwargs)
    if not isinstance(embedding_model, Embedder):
        raise TypeError(
            "embedding_model must be a model name or implement embed_documents/embed_query"
        )
    return embedding_model
