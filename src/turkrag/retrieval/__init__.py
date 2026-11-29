"""Turkish-aware retrieval: stem-aware BM25, dense vector search and hybrid RRF.

Example:
    >>> from turkrag.retrieval import BM25Retriever
    >>> r = BM25Retriever(["Ankara'nın nüfusu arttı.", "Kitaplarımızı okuduk."])
    >>> r.search("kitap okumak", k=1)[0].index
    1
"""

from __future__ import annotations

from turkrag.retrieval.base import Retriever, SearchResult, register_retriever, retrievers
from turkrag.retrieval.bm25 import BM25Retriever

__all__ = [
    "BM25Retriever",
    "Retriever",
    "SearchResult",
    "register_retriever",
    "retrievers",
]
