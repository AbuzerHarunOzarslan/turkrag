"""LangChain adapters: a Turkish text splitter and a retriever wrapper.

Requires ``pip install "turkrag[langchain]"``.

Examples:
    >>> from turkrag.integrations.langchain import TurkishTextSplitter, TurkRAGRetriever
    >>> docs = TurkishTextSplitter(max_chars=40).create_documents(
    ...     ["Dr. Ali kitap okudu. Ayşe parka gitti. Hava güzeldi."]
    ... )
    >>> [d.page_content for d in docs]
    ['Dr. Ali kitap okudu. Ayşe parka gitti.', 'Hava güzeldi.']
    >>> retriever = TurkRAGRetriever.from_documents(docs, kind="bm25", k=1)
    >>> retriever.invoke("kitaplar")[0].page_content
    'Dr. Ali kitap okudu. Ayşe parka gitti.'
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import TextSplitter
from pydantic import ConfigDict

from turkrag.chunking.base import Chunker
from turkrag.chunking.sentence import SentenceChunker
from turkrag.retrieval.base import Retriever, retrievers

__all__ = ["TurkRAGRetriever", "TurkishTextSplitter"]


class TurkishTextSplitter(TextSplitter):
    """A LangChain ``TextSplitter`` backed by a TürkRAG chunker.

    Sentences are never cut and Turkish abbreviations are respected.

    Args:
        chunker: Any :class:`~turkrag.chunking.Chunker`. Defaults to
            ``SentenceChunker(max_chars, overlap_sentences)``.
        max_chars: Used when ``chunker`` is not given.
        overlap_sentences: Used when ``chunker`` is not given.
        **kwargs: Passed to LangChain's ``TextSplitter`` (e.g. ``add_start_index``).
    """

    def __init__(
        self,
        chunker: Chunker | None = None,
        max_chars: int = 800,
        overlap_sentences: int = 0,
        **kwargs: Any,
    ) -> None:
        self.chunker = chunker or SentenceChunker(
            max_chars=max_chars, overlap_sentences=overlap_sentences
        )
        size = getattr(self.chunker, "max_chars", None) or max_chars
        kwargs.setdefault("chunk_size", size)
        kwargs.setdefault("chunk_overlap", 0)
        super().__init__(**kwargs)

    def split_text(self, text: str) -> list[str]:
        """Split ``text`` with the wrapped chunker.

        Args:
            text: Source text.

        Returns:
            Chunk strings.
        """
        return self.chunker.split(text)


class TurkRAGRetriever(BaseRetriever):
    """Expose any TürkRAG retriever as a LangChain ``BaseRetriever``.

    The relevance score is added to each document's metadata as ``"score"``.

    Attributes:
        retriever: The wrapped :class:`~turkrag.retrieval.Retriever`.
        k: Number of documents to return.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    retriever: Retriever
    k: int = 4

    @classmethod
    def from_documents(
        cls,
        documents: Sequence[Document],
        kind: Literal["bm25", "vector", "hybrid"] | str = "hybrid",
        k: int = 4,
        **kwargs: Any,
    ) -> TurkRAGRetriever:
        """Index LangChain documents with a registered TürkRAG retriever.

        Args:
            documents: Documents to index; their metadata is preserved.
            kind: Registered retriever name (``"bm25"``, ``"vector"``, ``"hybrid"``).
            k: Number of documents to return per query.
            **kwargs: Arguments for the retriever's ``from_texts`` (e.g.
                ``stemmer``, ``embedding_model``).

        Returns:
            The LangChain retriever.
        """
        texts = [d.page_content for d in documents]
        metadatas = [dict(d.metadata) for d in documents]
        retriever = retrievers.get(kind).from_texts(texts, metadatas=metadatas, **kwargs)
        return cls(retriever=retriever, k=k)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [
            Document(page_content=r.text, metadata={**r.metadata, "score": r.score})
            for r in self.retriever.search(query, k=self.k)
        ]
