"""Rank fusion and the hybrid (lexical + dense) retriever."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from turkrag.retrieval.base import Retriever, SearchResult, TextLike, _check_k, register_retriever
from turkrag.retrieval.bm25 import BM25Retriever
from turkrag.retrieval.embeddings import EmbedderLike
from turkrag.retrieval.vector import DEFAULT_EMBEDDING_MODEL, VectorRetriever
from turkrag.stem.base import StemmerLike

__all__ = ["HybridRetriever", "reciprocal_rank_fusion", "weighted_score_fusion"]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[int, float]]:
    """Fuse ranked lists of document ids with Reciprocal Rank Fusion.

    ``score(d) = sum_i weights[i] / (k + rank_i(d))`` with 1-based ranks; a
    document missing from a list gets no contribution from it (Cormack et al.,
    2009).

    Args:
        rankings: One ranked list of document ids per retriever, best first.
        k: Smoothing constant; larger values flatten the rank differences.
        weights: Optional weight per ranking (default: all 1.0).

    Returns:
        ``(doc_id, score)`` pairs sorted by decreasing fused score; ties keep
        the order of first appearance.

    Examples:
        >>> reciprocal_rank_fusion([[1, 2, 3], [3, 1]], k=1)
        [(1, 0.8333333333333333), (3, 0.75), (2, 0.3333333333333333)]
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError(f"Got {len(weights)} weights for {len(rankings)} rankings")
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    scores: dict[int, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += weight / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


def weighted_score_fusion(
    scored: Sequence[Sequence[tuple[int, float]]],
    weights: Sequence[float] | None = None,
) -> list[tuple[int, float]]:
    """Fuse retrieved ``(doc_id, score)`` lists after per-list min-max scaling.

    Each retriever's scores are mapped to ``0..1`` over its own returned set;
    a document missing from a list gets no contribution from it. The scaled
    scores are multiplied by ``weights`` and summed. A retriever whose scores
    are all equal contributes its weight to each returned document.

    Args:
        scored: One scored result list per retriever.
        weights: Optional weight per retriever (default: all 1.0).

    Returns:
        ``(doc_id, score)`` pairs sorted by decreasing fused score; ties keep
        the order of first appearance.
    """
    if weights is None:
        weights = [1.0] * len(scored)
    if len(weights) != len(scored):
        raise ValueError(f"Got {len(weights)} weights for {len(scored)} retrievers")
    scores: dict[int, float] = defaultdict(float)
    for entries, weight in zip(scored, weights, strict=True):
        if not entries:
            continue
        values = [score for _, score in entries]
        low, high = min(values), max(values)
        span = high - low
        for doc_id, score in entries:
            scaled = 1.0 if span == 0 else (score - low) / span
            scores[doc_id] += weight * scaled
    return sorted(scores.items(), key=lambda item: -item[1])


@register_retriever("hybrid")
class HybridRetriever(Retriever):
    """Combine several retrievers over the same corpus with rank or score fusion.

    The usual setup is stem-aware BM25 (good at exact names, numbers and rare
    words) plus dense vectors (good at paraphrases); build it with
    :meth:`from_texts`. ``fusion="rrf"`` uses reciprocal rank fusion;
    ``fusion="weighted"`` uses min-max normalized score fusion.

    Args:
        retrievers: Retrievers indexed over the *same* texts in the same order.
        weights: Optional weight per retriever (RRF or weighted fusion).
        rrf_k: RRF smoothing constant.
        candidate_k: How many results to take from each retriever before fusion.
        fusion: ``"rrf"`` (default) or ``"weighted"`` min-max score fusion.

    Examples:
        >>> from turkrag.retrieval import BM25Retriever
        >>> docs = ["Kızılırmak en uzun nehirdir.", "Ankara başkenttir."]
        >>> hybrid = HybridRetriever([BM25Retriever(docs), BM25Retriever(docs, stemmer="prefix")])
        >>> hybrid.search("nehir", k=1)[0].text
        'Kızılırmak en uzun nehirdir.'
    """

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        weights: Sequence[float] | None = None,
        rrf_k: int = 60,
        candidate_k: int = 50,
        fusion: Literal["rrf", "weighted"] = "rrf",
    ) -> None:
        if fusion not in ("rrf", "weighted"):
            raise ValueError(f"fusion must be 'rrf' or 'weighted', got {fusion!r}")
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        first = retrievers[0]
        for other in retrievers[1:]:
            if other.texts != first.texts:
                raise ValueError("All retrievers must index the same texts in the same order")
        if weights is not None and len(weights) != len(retrievers):
            raise ValueError(f"Got {len(weights)} weights for {len(retrievers)} retrievers")
        _check_k(candidate_k)
        super().__init__(first.texts, first.metadatas)
        self.retrievers = list(retrievers)
        self.weights = list(weights) if weights is not None else None
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k
        self.fusion = fusion

    @classmethod
    def from_texts(  # type: ignore[override]
        cls,
        texts: Sequence[TextLike],
        embedding_model: EmbedderLike = DEFAULT_EMBEDDING_MODEL,
        stemmer: StemmerLike = "snowball",
        metadatas: Sequence[Mapping[str, Any]] | None = None,
        weights: Sequence[float] | None = None,
        rrf_k: int = 60,
        candidate_k: int = 50,
        bm25_kwargs: Mapping[str, Any] | None = None,
        vector_kwargs: Mapping[str, Any] | None = None,
        fusion: Literal["rrf", "weighted"] = "rrf",
    ) -> HybridRetriever:
        """Build BM25 + vector retrieval over ``texts`` and fuse the results.

        Args:
            texts: Documents (strings or chunks).
            embedding_model: Model id or :class:`~turkrag.retrieval.embeddings.Embedder`.
            stemmer: Stemmer for the BM25 side.
            metadatas: Optional metadata per document.
            weights: ``(bm25_weight, vector_weight)``; default equal weights.
            rrf_k: RRF smoothing constant.
            candidate_k: Results taken from each retriever before fusion.
            fusion: ``"rrf"`` (default) or ``"weighted"`` min-max score fusion.
            bm25_kwargs: Extra :class:`BM25Retriever` arguments (``k1``, ``b``...).
            vector_kwargs: Extra :class:`VectorRetriever` arguments
                (``query_prefix``, ``device``...).

        Returns:
            A hybrid retriever.
        """
        bm25 = BM25Retriever(texts, metadatas, stemmer=stemmer, **dict(bm25_kwargs or {}))
        vector = VectorRetriever(
            texts, metadatas, embedding_model=embedding_model, **dict(vector_kwargs or {})
        )
        return cls(
            [bm25, vector],
            weights=weights,
            rrf_k=rrf_k,
            candidate_k=candidate_k,
            fusion=fusion,
        )

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        """Search every retriever and fuse their rankings.

        Args:
            query: Search query.
            k: Maximum number of results.

        Returns:
            Results sorted by decreasing fused score.
        """
        _check_k(k)
        scored = [
            [(r.index, r.score) for r in retriever.search(query, k=max(k, self.candidate_k))]
            for retriever in self.retrievers
        ]
        return self._fuse(scored, k)

    def search_many(self, queries: Any, k: int = 5) -> list[list[SearchResult]]:
        """Batched hybrid search (uses each retriever's batched search).

        Args:
            queries: Search queries.
            k: Maximum number of results per query.

        Returns:
            One result list per query.
        """
        _check_k(k)
        queries = list(queries)
        per_retriever = [
            retriever.search_many(queries, k=max(k, self.candidate_k))
            for retriever in self.retrievers
        ]
        out = []
        for qi in range(len(queries)):
            scored = [[(r.index, r.score) for r in results[qi]] for results in per_retriever]
            out.append(self._fuse(scored, k))
        return out

    def _fuse(self, scored: list[list[tuple[int, float]]], k: int) -> list[SearchResult]:
        if self.fusion == "weighted":
            fused = weighted_score_fusion(scored, weights=self.weights)
        else:
            rankings = [[doc_id for doc_id, _ in entries] for entries in scored]
            fused = reciprocal_rank_fusion(rankings, k=self.rrf_k, weights=self.weights)
        return [self._result(doc_id, score) for doc_id, score in fused[:k]]

    def __repr__(self) -> str:
        inner = ", ".join(repr(r) for r in self.retrievers)
        return f"HybridRetriever([{inner}], rrf_k={self.rrf_k}, fusion={self.fusion!r})"
