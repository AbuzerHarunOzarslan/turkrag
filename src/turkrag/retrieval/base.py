"""Retriever interface, search results and the retriever registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from turkrag._registry import Registry
from turkrag.chunking.base import Chunk

__all__ = [
    "Retriever",
    "SearchResult",
    "TextLike",
    "register_retriever",
    "retrievers",
]

#: Documents can be given as plain strings or as :class:`~turkrag.chunking.Chunk` objects.
TextLike = str | Chunk


@dataclass(frozen=True)
class SearchResult:
    """One retrieved document.

    Attributes:
        text: Document text.
        score: Retriever-specific relevance score (higher is better).
        index: Position of the document in the indexed corpus.
        metadata: Metadata given at indexing time (plus chunk offsets for
            :class:`~turkrag.chunking.Chunk` inputs).
    """

    text: str
    score: float
    index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.text


class Retriever(ABC):
    """Base class for retrievers over a fixed corpus.

    Args:
        texts: Documents to index (strings or chunks).
        metadatas: Optional metadata dict per document.

    Raises:
        ValueError: If ``texts`` is empty or ``metadatas`` has a different length.
    """

    def __init__(
        self,
        texts: Sequence[TextLike],
        metadatas: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        if len(texts) == 0:
            raise ValueError("Cannot build a retriever over an empty corpus")
        if metadatas is not None and len(metadatas) != len(texts):
            raise ValueError(f"Got {len(metadatas)} metadata entries for {len(texts)} texts")
        self.texts: list[str] = []
        self.metadatas: list[dict[str, Any]] = []
        for i, item in enumerate(texts):
            meta = dict(metadatas[i]) if metadatas is not None else {}
            if isinstance(item, Chunk):
                meta = {**item.metadata, "start": item.start, "end": item.end, **meta}
                self.texts.append(item.text)
            else:
                self.texts.append(item)
            self.metadatas.append(meta)

    @classmethod
    def from_texts(cls, texts: Sequence[TextLike], **kwargs: Any) -> Retriever:
        """Build the retriever from documents.

        Args:
            texts: Documents to index.
            **kwargs: Constructor arguments.

        Returns:
            A ready-to-search retriever.
        """
        return cls(texts, **kwargs)

    @abstractmethod
    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        """Return the ``k`` most relevant documents for ``query``.

        Args:
            query: Search query.
            k: Maximum number of results.

        Returns:
            Results sorted by decreasing score. May contain fewer than ``k``
            results (e.g. BM25 drops documents with no matching term).
        """

    def search_many(self, queries: Iterable[str], k: int = 5) -> list[list[SearchResult]]:
        """Run :meth:`search` for several queries.

        Subclasses may override this with a batched implementation.

        Args:
            queries: Search queries.
            k: Maximum number of results per query.

        Returns:
            One result list per query.
        """
        return [self.search(q, k=k) for q in queries]

    def _result(self, index: int, score: float) -> SearchResult:
        return SearchResult(
            text=self.texts[index],
            score=float(score),
            index=index,
            metadata=self.metadatas[index],
        )

    def __len__(self) -> int:
        return len(self.texts)


retrievers: Registry[Retriever] = Registry("retriever")
register_retriever = retrievers.register


def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
