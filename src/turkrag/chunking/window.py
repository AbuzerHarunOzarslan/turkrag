"""Sliding-window chunker over sentences."""

from __future__ import annotations

from turkrag.chunking._packing import Span, span_length
from turkrag.chunking.base import (
    Chunk,
    Chunker,
    _check_non_negative,
    _check_positive,
    register_chunker,
)
from turkrag.text.sentences import SentenceSplitter

__all__ = ["WindowChunker"]


@register_chunker("window")
class WindowChunker(Chunker):
    """Slide a fixed-size window of sentences over the text.

    Each chunk holds ``window_sentences`` sentences; consecutive chunks share
    ``overlap_sentences`` sentences. If ``max_chars`` is set, a window is
    shortened (down to one sentence) until it fits.

    Args:
        window_sentences: Number of sentences per chunk.
        overlap_sentences: Number of sentences shared by consecutive chunks.
            Must be smaller than ``window_sentences``.
        max_chars: Optional maximum chunk length in characters.
        splitter: Custom sentence splitter.

    Examples:
        >>> text = "Bir. İki. Üç. Dört."
        >>> WindowChunker(window_sentences=2, overlap_sentences=1).split(text)
        ['Bir. İki.', 'İki. Üç.', 'Üç. Dört.']
    """

    def __init__(
        self,
        window_sentences: int = 3,
        overlap_sentences: int = 1,
        max_chars: int | None = None,
        splitter: SentenceSplitter | None = None,
    ) -> None:
        super().__init__(splitter)
        _check_positive("window_sentences", window_sentences)
        _check_non_negative("overlap_sentences", overlap_sentences)
        if overlap_sentences >= window_sentences:
            raise ValueError(
                f"overlap_sentences ({overlap_sentences}) must be smaller than "
                f"window_sentences ({window_sentences})"
            )
        if max_chars is not None:
            _check_positive("max_chars", max_chars)
        self.window_sentences = window_sentences
        self.overlap_sentences = overlap_sentences
        self.max_chars = max_chars

    def chunk(self, text: str) -> list[Chunk]:
        """Split ``text`` into overlapping sentence windows.

        Args:
            text: Source document.

        Returns:
            Chunks in document order.
        """
        spans = list(self.splitter.spans(text))
        windows: list[list[Span]] = []
        i = prev_end = 0
        while i < len(spans):
            end = min(i + self.window_sentences, len(spans))
            if self.max_chars is not None:
                while end - i > 1 and span_length(spans[i:end]) > self.max_chars:
                    end -= 1
            # A shrunken window can be fully contained in the previous one; skip it.
            if not windows or end > prev_end:
                windows.append(spans[i:end])
                prev_end = end
            if end == len(spans):
                break
            i += max(1, (end - i) - self.overlap_sentences)
        return self._make_chunks(text, windows, "window")

    def __repr__(self) -> str:
        return (
            f"WindowChunker(window_sentences={self.window_sentences}, "
            f"overlap_sentences={self.overlap_sentences}, max_chars={self.max_chars})"
        )
