"""LlamaIndex adapter: a node parser backed by a TürkRAG chunker.

Requires ``pip install "turkrag[llamaindex]"``.

Examples:
    >>> from llama_index.core import Document
    >>> from turkrag.integrations.llamaindex import TurkishNodeParser
    >>> parser = TurkishNodeParser.from_defaults(max_chars=40)
    >>> nodes = parser.get_nodes_from_documents(
    ...     [Document(text="Prof. Dr. Ayşe geldi. Ders başladı. Herkes dinledi.")]
    ... )
    >>> [n.get_content() for n in nodes]
    ['Prof. Dr. Ayşe geldi. Ders başladı.', 'Herkes dinledi.']
"""

from __future__ import annotations

from typing import Any

from llama_index.core.node_parser.interface import TextSplitter
from pydantic import Field

from turkrag.chunking.base import Chunker
from turkrag.chunking.sentence import SentenceChunker

__all__ = ["TurkishNodeParser"]


class TurkishNodeParser(TextSplitter):
    """A LlamaIndex node parser that never cuts Turkish sentences."""

    chunker: Any = Field(description="A turkrag.chunking.Chunker instance.", exclude=True)

    @classmethod
    def from_defaults(
        cls,
        chunker: Chunker | None = None,
        max_chars: int = 800,
        overlap_sentences: int = 0,
        **kwargs: Any,
    ) -> TurkishNodeParser:
        """Create the parser.

        Args:
            chunker: Any :class:`~turkrag.chunking.Chunker`; defaults to
                ``SentenceChunker(max_chars, overlap_sentences)``.
            max_chars: Used when ``chunker`` is not given.
            overlap_sentences: Used when ``chunker`` is not given.
            **kwargs: LlamaIndex ``NodeParser`` options
                (``include_metadata``, ``include_prev_next_rel``...).

        Returns:
            The node parser.
        """
        chunker = chunker or SentenceChunker(
            max_chars=max_chars, overlap_sentences=overlap_sentences
        )
        return cls(chunker=chunker, **kwargs)

    @classmethod
    def class_name(cls) -> str:
        """Return the LlamaIndex serialization name."""
        return "TurkishNodeParser"

    def split_text(self, text: str) -> list[str]:
        """Split ``text`` with the wrapped chunker.

        Args:
            text: Source text.

        Returns:
            Chunk strings.
        """
        chunker: Chunker = self.chunker
        return chunker.split(text)
