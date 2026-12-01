"""Sentence-boundary-safe chunkers for Turkish text.

All chunkers split text with :class:`turkrag.text.SentenceSplitter`, so
abbreviations such as ``Dr.``, ``vb.`` or ``T.C.`` never cause a cut, and a
chunk boundary always falls between two sentences.

Examples:
    >>> from turkrag.chunking import SentenceChunker
    >>> SentenceChunker(max_chars=800).split("Prof. Dr. Ali geldi. Ders başladı.")
    ['Prof. Dr. Ali geldi. Ders başladı.']
"""

from __future__ import annotations

from turkrag.chunking.base import Chunk, Chunker, chunkers, get_chunker, register_chunker
from turkrag.chunking.markdown_header import MarkdownHeaderChunker
from turkrag.chunking.paragraph import ParagraphChunker
from turkrag.chunking.semantic import SemanticChunker
from turkrag.chunking.sentence import SentenceChunker
from turkrag.chunking.window import WindowChunker

__all__ = [
    "Chunk",
    "Chunker",
    "MarkdownHeaderChunker",
    "ParagraphChunker",
    "SemanticChunker",
    "SentenceChunker",
    "WindowChunker",
    "chunkers",
    "get_chunker",
    "register_chunker",
]
