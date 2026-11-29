"""Stem-aware BM25 retrieval."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
from rank_bm25 import BM25L, BM25Okapi, BM25Plus

from turkrag.retrieval.base import Retriever, SearchResult, TextLike, _check_k, register_retriever
from turkrag.stem.base import StemmerLike, get_stemmer
from turkrag.text.tokenize import tokenize

__all__ = ["BM25Retriever"]


class _BM25OkapiPositiveIDF(BM25Okapi):  # type: ignore[misc]
    """BM25Okapi with the Lucene IDF ``log(1 + (N - n + 0.5) / (n + 0.5))``.

    The classic Okapi IDF is zero or negative for terms in half of the corpus or
    more, which makes small corpora (and frequent Turkish stems) unsearchable.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))


_VARIANTS = {"okapi": _BM25OkapiPositiveIDF, "l": BM25L, "plus": BM25Plus}


@register_retriever("bm25")
class BM25Retriever(Retriever):
    """BM25 over Turkish stems.

    Documents and queries go through the same analysis: Turkish normalization
    and tokenization (:func:`turkrag.text.tokenize`), optional stopword removal,
    then stemming. With the default Snowball stemmer, the query word ``kitap``
    matches ``kitaplarımızdan`` in a document.

    Args:
        texts: Documents to index.
        metadatas: Optional metadata per document.
        stemmer: Stemmer name, instance or ``None`` for no stemming.
        k1: BM25 term-frequency saturation.
        b: BM25 length normalization.
        variant: ``"okapi"`` (with Lucene's always-positive IDF), ``"l"`` (BM25L)
            or ``"plus"`` (BM25+).
        stopwords: Words to drop before stemming (compared after lowercasing).

    Examples:
        >>> docs = ["Kitaplarımızdan biri kayboldu.", "Bugün hava çok güzel."]
        >>> BM25Retriever(docs).search("kitap", k=1)[0].text
        'Kitaplarımızdan biri kayboldu.'
    """

    def __init__(
        self,
        texts: Sequence[TextLike],
        metadatas: Sequence[Mapping[str, Any]] | None = None,
        stemmer: StemmerLike = "snowball",
        k1: float = 1.5,
        b: float = 0.75,
        variant: Literal["okapi", "l", "plus"] = "okapi",
        stopwords: Iterable[str] | None = None,
    ) -> None:
        super().__init__(texts, metadatas)
        if variant not in _VARIANTS:
            raise ValueError(f"variant must be one of {sorted(_VARIANTS)}, got {variant!r}")
        self.stemmer = get_stemmer(stemmer)
        self.stopwords = frozenset(t for w in (stopwords or ()) for t in tokenize(w))
        self.variant = variant
        corpus = [self.analyze(text) for text in self.texts]
        self._bm25 = _VARIANTS[variant](corpus, k1=k1, b=b)

    def analyze(self, text: str) -> list[str]:
        """Turn text into the index terms used by this retriever.

        Args:
            text: Raw text.

        Returns:
            Stemmed tokens without stopwords.
        """
        tokens = tokenize(text)
        if self.stopwords:
            tokens = [t for t in tokens if t not in self.stopwords]
        return self.stemmer.stem_tokens(tokens)

    def get_scores(self, query: str) -> np.ndarray[Any, np.dtype[np.float64]]:
        """Score every document for ``query``.

        Args:
            query: Search query.

        Returns:
            Array of BM25 scores, one per document.
        """
        terms = self.analyze(query)
        if not terms or self._bm25.avgdl == 0:
            return np.zeros(len(self.texts))
        return np.asarray(self._bm25.get_scores(terms), dtype=np.float64)

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        """Return the ``k`` best-scoring documents that share a term with ``query``.

        Args:
            query: Search query.
            k: Maximum number of results.

        Returns:
            Results sorted by decreasing BM25 score; documents with a zero
            score are omitted.
        """
        _check_k(k)
        scores = self.get_scores(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [self._result(int(i), scores[i]) for i in order if scores[i] > 0]

    def __repr__(self) -> str:
        return (
            f"BM25Retriever(n_docs={len(self)}, stemmer={self.stemmer!r}, variant={self.variant!r})"
        )
