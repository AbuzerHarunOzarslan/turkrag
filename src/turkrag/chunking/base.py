"""Chunker interface, the :class:`Chunk` data type and the chunker registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from turkrag._registry import Registry
from turkrag.text.sentences import SentenceSplitter

__all__ = ["Chunk", "Chunker", "chunkers", "get_chunker", "register_chunker"]

Span = tuple[int, int]


@dataclass(frozen=True)
class Chunk:
    """A piece of a document.

    Attributes:
        text: Chunk text, an exact slice of the source: ``source[start:end]``.
        start: Start character offset in the source text.
        end: End character offset (exclusive) in the source text.
        index: Position of the chunk in the output list.
        metadata: Extra information, e.g. the number of sentences.
    """

    text: str
    start: int
    end: int
    index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.text

    def __len__(self) -> int:
        return len(self.text)

    def to_dict(self) -> dict[str, Any]:
        """Convert the chunk to a plain dictionary.

        Returns:
            A dictionary with the keys ``text``, ``start``, ``end``, ``index``
            and ``metadata``. ``metadata`` is a copy.

        Examples:
            >>> Chunk("Bir.", 0, 4, 0, {"n_sentences": 1}).to_dict()
            {'text': 'Bir.', 'start': 0, 'end': 4, 'index': 0, 'metadata': {'n_sentences': 1}}
        """
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "index": self.index,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        """Create a chunk from a dictionary produced by :meth:`to_dict`.

        Args:
            data: Dictionary with the keys ``text``, ``start``, ``end`` and
                ``index``; ``metadata`` is optional.

        Returns:
            The chunk; its ``metadata`` is a copy of ``data["metadata"]``.

        Examples:
            >>> chunk = Chunk("Bir.", 0, 4, 0, {"n_sentences": 1})
            >>> Chunk.from_dict(chunk.to_dict()) == chunk
            True
        """
        return cls(
            text=data["text"],
            start=data["start"],
            end=data["end"],
            index=data["index"],
            metadata=dict(data.get("metadata", {})),
        )


class Chunker(ABC):
    """Base class for all chunkers.

    Subclasses implement :meth:`chunk`. Every chunker in TürkRAG keeps sentences
    intact: a chunk boundary always falls between two sentences.

    Args:
        splitter: Sentence splitter. Defaults to a :class:`SentenceSplitter`
            with the bundled Turkish abbreviation dictionary.
    """

    def __init__(self, splitter: SentenceSplitter | None = None) -> None:
        self.splitter = splitter if splitter is not None else SentenceSplitter()

    @abstractmethod
    def chunk(self, text: str) -> list[Chunk]:
        """Split ``text`` into chunks with offsets and metadata.

        Args:
            text: Source document.

        Returns:
            Chunks in document order.
        """

    def split(self, text: str) -> list[str]:
        """Split ``text`` into chunk strings.

        Args:
            text: Source document.

        Returns:
            Chunk texts in document order.
        """
        return [c.text for c in self.chunk(text)]

    def split_many(self, texts: Iterable[str]) -> list[str]:
        """Split several documents and concatenate the chunk strings.

        Args:
            texts: Source documents.

        Returns:
            All chunk texts, document by document.
        """
        return [piece for text in texts for piece in self.split(text)]

    # ------------------------------------------------------------ helpers

    @staticmethod
    def _make_chunks(text: str, groups: Sequence[Sequence[Span]], name: str) -> list[Chunk]:
        """Turn groups of sentence spans into :class:`Chunk` objects."""
        chunks = []
        for i, spans in enumerate(groups):
            start, end = spans[0][0], spans[-1][1]
            chunks.append(
                Chunk(
                    text=text[start:end],
                    start=start,
                    end=end,
                    index=i,
                    metadata={"chunker": name, "n_sentences": len(spans)},
                )
            )
        return chunks


chunkers: Registry[Chunker] = Registry("chunker")
register_chunker = chunkers.register


def get_chunker(name: str, **kwargs: Any) -> Chunker:
    """Create a registered chunker by name.

    Args:
        name: ``"sentence"``, ``"paragraph"``, ``"window"`` or any name
            registered with :func:`register_chunker`.
        **kwargs: Constructor arguments.

    Returns:
        A chunker instance.

    Examples:
        >>> get_chunker("sentence", max_chars=200).split("Dr. Ali geldi. Gitti.")
        ['Dr. Ali geldi. Gitti.']
    """
    return chunkers.create(name, **kwargs)


def _check_positive(name: str, value: int) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _check_non_negative(name: str, value: int) -> None:
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")


def _length_repr(length_function: Callable[[str], int]) -> str:
    """``repr`` fragment for a custom ``length_function`` (empty for ``len``)."""
    if length_function is len:
        return ""
    name = getattr(length_function, "__name__", type(length_function).__name__)
    return f", length_function={name}"
