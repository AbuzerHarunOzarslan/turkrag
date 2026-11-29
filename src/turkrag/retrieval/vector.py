"""Dense vector retrieval with exact (brute-force) cosine similarity."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from turkrag.retrieval.base import Retriever, SearchResult, TextLike, _check_k, register_retriever
from turkrag.retrieval.embeddings import EmbedderLike, get_embedder

__all__ = ["VectorRetriever"]

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


@register_retriever("vector")
class VectorRetriever(Retriever):
    """Dense retrieval over an in-memory matrix of embeddings.

    Search is exact: the query vector is compared with every document vector.
    This is fast enough for hundreds of thousands of chunks; use a vector
    database for larger corpora (out of scope for TürkRAG).

    Args:
        texts: Documents to index.
        metadatas: Optional metadata per document.
        embedding_model: Hugging Face model id (needs ``turkrag[vector]``) or an
            object implementing :class:`~turkrag.retrieval.embeddings.Embedder`.
        **embedder_kwargs: Passed to
            :class:`~turkrag.retrieval.embeddings.SentenceTransformerEmbedder`
            when ``embedding_model`` is a name (``query_prefix``, ``device``...).
    """

    def __init__(
        self,
        texts: Sequence[TextLike],
        metadatas: Sequence[Mapping[str, Any]] | None = None,
        embedding_model: EmbedderLike = DEFAULT_EMBEDDING_MODEL,
        **embedder_kwargs: Any,
    ) -> None:
        super().__init__(texts, metadatas)
        self.embedder = get_embedder(embedding_model, **embedder_kwargs)
        vectors = np.asarray(self.embedder.embed_documents(self.texts), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(self.texts):
            raise ValueError(
                f"Embedder returned shape {vectors.shape} for {len(self.texts)} documents"
            )
        self.embeddings = _l2_normalize(vectors)

    def get_scores(self, query: str) -> np.ndarray[Any, np.dtype[np.float32]]:
        """Cosine similarity between ``query`` and every document.

        Args:
            query: Search query.

        Returns:
            Array of similarities, one per document.
        """
        q = _l2_normalize(np.asarray(self.embedder.embed_query(query), dtype=np.float32)[None, :])
        scores: np.ndarray[Any, np.dtype[np.float32]] = self.embeddings @ q[0]
        return scores

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        """Return the ``k`` documents most similar to ``query``.

        Args:
            query: Search query.
            k: Maximum number of results.

        Returns:
            Results sorted by decreasing cosine similarity.
        """
        _check_k(k)
        return self._top_k(self.get_scores(query), k)

    def search_many(self, queries: Iterable[str], k: int = 5) -> list[list[SearchResult]]:
        """Batched search: embeds all queries at once when the embedder supports it.

        Args:
            queries: Search queries.
            k: Maximum number of results per query.

        Returns:
            One result list per query.
        """
        _check_k(k)
        queries = list(queries)
        embed_queries = getattr(self.embedder, "embed_queries", None)
        if embed_queries is None or not queries:
            return [self.search(q, k=k) for q in queries]
        q = _l2_normalize(np.asarray(embed_queries(queries), dtype=np.float32))
        all_scores = q @ self.embeddings.T
        return [self._top_k(scores, k) for scores in all_scores]

    def _top_k(self, scores: np.ndarray[Any, Any], k: int) -> list[SearchResult]:
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [self._result(int(i), float(scores[i])) for i in top]

    def __repr__(self) -> str:
        return f"VectorRetriever(n_docs={len(self)}, embedder={self.embedder!r})"


def _l2_normalize(
    x: np.ndarray[Any, np.dtype[np.float32]],
) -> np.ndarray[Any, np.dtype[np.float32]]:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    out: np.ndarray[Any, np.dtype[np.float32]] = x / norms
    return out
