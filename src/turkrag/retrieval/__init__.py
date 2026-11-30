"""Turkish-aware retrieval: stem-aware BM25, dense vector search and hybrid RRF.

Examples:
    >>> from turkrag.retrieval import BM25Retriever
    >>> r = BM25Retriever(["Ankara'nın nüfusu arttı.", "Kitaplarımızı okuduk."])
    >>> r.search("kitap okumak", k=1)[0].index
    1
"""

from __future__ import annotations

from turkrag.retrieval.base import Retriever, SearchResult, register_retriever, retrievers
from turkrag.retrieval.bm25 import BM25Retriever
from turkrag.retrieval.embeddings import (
    Embedder,
    SentenceTransformerEmbedder,
    get_embedder,
    known_prefixes,
)
from turkrag.retrieval.fusion import (
    HybridRetriever,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)
from turkrag.retrieval.vector import VectorRetriever

__all__ = [
    "BM25Retriever",
    "Embedder",
    "HybridRetriever",
    "Retriever",
    "SearchResult",
    "SentenceTransformerEmbedder",
    "VectorRetriever",
    "get_embedder",
    "known_prefixes",
    "reciprocal_rank_fusion",
    "register_retriever",
    "retrievers",
    "weighted_score_fusion",
]
