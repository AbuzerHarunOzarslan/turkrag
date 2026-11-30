"""Sentence-packing chunker."""

from __future__ import annotations

from collections.abc import Callable

from turkrag.chunking._packing import pack
from turkrag.chunking.base import (
    Chunk,
    Chunker,
    _check_non_negative,
    _check_positive,
    _length_repr,
    register_chunker,
)
from turkrag.text.sentences import SentenceSplitter

__all__ = ["SentenceChunker"]


@register_chunker("sentence")
class SentenceChunker(Chunker):
    """Pack consecutive sentences into chunks of at most ``max_chars`` characters.

    Sentences are never cut. A single sentence longer than ``max_chars`` becomes
    a chunk on its own (so ``max_chars`` is a soft limit).

    Args:
        max_chars: Maximum chunk length, measured with ``length_function``
            (characters by default).
        overlap_sentences: Number of trailing sentences of a chunk repeated at
            the start of the next one (only if they fit within ``max_chars``).
        length_function: Measure chunk size with this function instead of
            character count, e.g. ``lambda s: len(s.split())`` for words.
        splitter: Custom sentence splitter.

    Examples:
        >>> text = "Dr. Ayşe geldi. Toplantı başladı. Konu T.C. bütçesiydi."
        >>> SentenceChunker(max_chars=40, overlap_sentences=1).split(text)
        ['Dr. Ayşe geldi. Toplantı başladı.', 'Toplantı başladı. Konu T.C. bütçesiydi.']
    """

    def __init__(
        self,
        max_chars: int = 800,
        overlap_sentences: int = 0,
        splitter: SentenceSplitter | None = None,
        *,
        length_function: Callable[[str], int] = len,
    ) -> None:
        super().__init__(splitter)
        _check_positive("max_chars", max_chars)
        _check_non_negative("overlap_sentences", overlap_sentences)
        self.max_chars = max_chars
        self.overlap_sentences = overlap_sentences
        self.length_function = length_function

    def chunk(self, text: str) -> list[Chunk]:
        """Split ``text`` into sentence-packed chunks.

        Args:
            text: Source document.

        Returns:
            Chunks in document order.
        """
        groups = [[span] for span in self.splitter.spans(text)]
        packed = pack(
            groups,
            self.max_chars,
            self.overlap_sentences,
            text=text,
            length=self.length_function,
        )
        return self._make_chunks(text, packed, "sentence")

    def __repr__(self) -> str:
        return (
            f"SentenceChunker(max_chars={self.max_chars}, "
            f"overlap_sentences={self.overlap_sentences}"
            f"{_length_repr(self.length_function)})"
        )
