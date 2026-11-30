"""Paragraph-preserving chunker."""

from __future__ import annotations

import re
from collections.abc import Callable

from turkrag.chunking._packing import Span, pack
from turkrag.chunking.base import (
    Chunk,
    Chunker,
    _check_non_negative,
    _check_positive,
    _length_repr,
    register_chunker,
)
from turkrag.text.sentences import SentenceSplitter

__all__ = ["ParagraphChunker"]

_PARAGRAPH_BREAK_RE = re.compile(r"\n[^\S\n]*\n\s*")


@register_chunker("paragraph")
class ParagraphChunker(Chunker):
    r"""Pack whole paragraphs into chunks of at most ``max_chars`` characters.

    Paragraphs are separated by an empty line. Consecutive paragraphs are merged
    while they fit. A paragraph longer than ``max_chars`` is split between its
    sentences, never inside a sentence.

    Args:
        max_chars: Maximum chunk length, measured with ``length_function``
            (characters by default).
        overlap_sentences: Number of trailing sentences of a chunk repeated at
            the start of the next one (only if they fit within ``max_chars``).
        length_function: Measure chunk size with this function instead of
            character count, e.g. ``lambda s: len(s.split())`` for words.
        splitter: Custom sentence splitter.

    Examples:
        >>> text = "Birinci paragraf. İki cümle.\n\nİkinci paragraf."
        >>> ParagraphChunker(max_chars=30).split(text)
        ['Birinci paragraf. İki cümle.', 'İkinci paragraf.']
    """

    def __init__(
        self,
        max_chars: int = 1500,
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
        """Split ``text`` into paragraph-packed chunks.

        Args:
            text: Source document.

        Returns:
            Chunks in document order.
        """
        breaks = [m.start() for m in _PARAGRAPH_BREAK_RE.finditer(text)]
        groups: list[list[Span]] = [[]]
        b = 0
        for span in self.splitter.spans(text):
            advanced = False
            while b < len(breaks) and breaks[b] < span[0]:
                b += 1
                advanced = True
            if advanced and groups[-1]:
                groups.append([])
            groups[-1].append(span)
        packed = pack(
            groups,
            self.max_chars,
            self.overlap_sentences,
            text=text,
            length=self.length_function,
        )
        return self._make_chunks(text, packed, "paragraph")

    def __repr__(self) -> str:
        return (
            f"ParagraphChunker(max_chars={self.max_chars}, "
            f"overlap_sentences={self.overlap_sentences}"
            f"{_length_repr(self.length_function)})"
        )
