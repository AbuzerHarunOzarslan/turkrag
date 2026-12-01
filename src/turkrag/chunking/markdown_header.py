"""Markdown-heading-aware chunker."""

from __future__ import annotations

import re

from turkrag.chunking._packing import Span, pack
from turkrag.chunking.base import (
    Chunk,
    Chunker,
    _check_non_negative,
    _check_positive,
    register_chunker,
)
from turkrag.text.sentences import SentenceSplitter

__all__ = ["MarkdownHeaderChunker"]

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")


def _fenced_spans(text: str) -> list[tuple[int, int]]:
    """Return character ranges covered by fenced code blocks."""
    spans: list[tuple[int, int]] = []
    fence_char = ""
    fence_len = 0
    start = 0
    pos = 0
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if not fence_char:
            match = _FENCE_RE.match(line)
            if match:
                marker = match.group(1)
                fence_char = marker[0]
                fence_len = len(marker)
                start = pos
        else:
            closing = stripped.rstrip()
            if closing and set(closing) == {fence_char} and len(closing) >= fence_len:
                spans.append((start, pos + len(line)))
                fence_char = ""
                fence_len = 0
        pos += len(line)
    if fence_char:
        spans.append((start, len(text)))
    return spans


@register_chunker("markdown")
class MarkdownHeaderChunker(Chunker):
    r"""Split Markdown at ``#`` headings and keep the heading path in metadata.

    Sentences are never cut. Each heading section is packed independently, so
    chunks never cross a heading boundary. Heading matches inside fenced code
    blocks are ignored.

    Args:
        max_chars: Maximum chunk length in characters.
        overlap_sentences: Number of trailing sentences of a chunk repeated at
            the start of the next one (only within the same heading section).
        splitter: Custom sentence splitter.

    Examples:
        >>> text = "# Başlık\nİçerik.\n## Alt\nDaha fazla."
        >>> [c.metadata["headings"] for c in MarkdownHeaderChunker().chunk(text)]
        ['# Başlık', '# Başlık > ## Alt']
    """

    def __init__(
        self,
        max_chars: int = 1500,
        overlap_sentences: int = 0,
        splitter: SentenceSplitter | None = None,
    ) -> None:
        super().__init__(splitter)
        _check_positive("max_chars", max_chars)
        _check_non_negative("overlap_sentences", overlap_sentences)
        self.max_chars = max_chars
        self.overlap_sentences = overlap_sentences

    def chunk(self, text: str) -> list[Chunk]:
        """Split ``text`` into heading-section chunks.

        Args:
            text: Source Markdown document.

        Returns:
            Chunks in document order with a ``headings`` metadata string.
        """
        sections: list[tuple[int, str]] = [(0, "")]
        stack: list[tuple[int, str]] = []
        fences = _fenced_spans(text)
        for heading in _HEADING_RE.finditer(text):
            if any(start <= heading.start() < end for start, end in fences):
                continue
            level = len(heading.group(1))
            label = f"{'#' * level} {heading.group(2).strip()}"
            stack = [(depth, name) for depth, name in stack if depth < level]
            stack.append((level, label))
            sections.append((heading.start(), " > ".join(name for _, name in stack)))

        packed: list[list[Span]] = []
        paths: list[str] = []
        for index, (start, path) in enumerate(sections):
            next_start = sections[index + 1][0] if index + 1 < len(sections) else len(text)
            section_text = text[start:next_start]
            section_spans = [(start + a, start + b) for a, b in self.splitter.spans(section_text)]
            if not section_spans:
                continue
            for group in pack([section_spans], self.max_chars, self.overlap_sentences):
                packed.append(group)
                paths.append(path)

        chunks = self._make_chunks(text, packed, "markdown")
        for chunk, path in zip(chunks, paths, strict=True):
            chunk.metadata["headings"] = path
        return chunks

    def __repr__(self) -> str:
        return (
            f"MarkdownHeaderChunker(max_chars={self.max_chars}, "
            f"overlap_sentences={self.overlap_sentences})"
        )
