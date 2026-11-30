"""Greedy packing of sentence spans into size-limited chunks."""

from __future__ import annotations

from collections.abc import Callable, Sequence

Span = tuple[int, int]


def span_length(
    spans: Sequence[Span],
    *,
    text: str | None = None,
    length: Callable[[str], int] = len,
) -> int:
    """Length of the source slice covered by ``spans``, in characters or via ``length``."""
    if not spans:
        return 0
    if text is None:
        return spans[-1][1] - spans[0][0]
    return length(text[spans[0][0] : spans[-1][1]])


def pack(
    groups: Sequence[Sequence[Span]],
    max_chars: int,
    overlap: int,
    *,
    text: str | None = None,
    length: Callable[[str], int] = len,
) -> list[list[Span]]:
    """Pack groups of sentence spans into chunks of at most ``max_chars``.

    A group (e.g. a paragraph) is kept whole when it fits; a group longer than
    ``max_chars`` is packed sentence by sentence. A single sentence longer than
    ``max_chars`` becomes its own chunk: sentences are never cut.

    When a new chunk starts, up to ``overlap`` trailing sentences of the previous
    chunk are repeated at its beginning, as long as the result still fits.

    Args:
        groups: Sentence spans grouped by preferred unit, in document order.
        max_chars: Soft size limit.
        overlap: Number of sentences to repeat between consecutive chunks.
        text: Source text, needed when ``length`` is not character count.
        length: Measure a source slice; defaults to character count.

    Returns:
        Chunks as lists of sentence spans.
    """
    chunks: list[list[Span]] = []
    current: list[Span] = []

    def flush() -> None:
        nonlocal current
        if current:
            chunks.append(current)
            current = []

    def start_with(units: list[Span]) -> list[Span]:
        """Start a new chunk: overlap tail from the last chunk, then ``units``."""
        tail = chunks[-1][-overlap:] if overlap and chunks else []
        # Never repeat sentences that are part of ``units`` themselves.
        tail = [s for s in tail if s[1] <= units[0][0]]
        while tail and span_length(tail + units, text=text, length=length) > max_chars:
            tail = tail[1:]
        return tail + units

    def add(units: list[Span]) -> None:
        nonlocal current
        if not current:
            current = start_with(units)
        elif span_length(current + units, text=text, length=length) <= max_chars:
            current = current + units
        else:
            flush()
            current = start_with(units)

    for raw_group in groups:
        if not raw_group:
            continue
        group = list(raw_group)
        if span_length(group, text=text, length=length) <= max_chars:
            add(group)
            continue
        # Oversized group: start a fresh chunk and pack its sentences one by one.
        flush()
        for sentence in group:
            add([sentence])
    flush()
    return chunks
