"""Turkish abbreviation dictionary used by the sentence splitter."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

from turkrag.text.casing import lower_tr

__all__ = ["Abbreviations", "load_abbreviations"]


def _clean(abbr: str) -> str:
    return lower_tr(abbr.strip()).rstrip(".")


@dataclass(frozen=True)
class Abbreviations:
    """A set of abbreviations split into two behaviour classes.

    Attributes:
        nonfinal: Abbreviations whose trailing period never ends a sentence
            (``dr``, ``prof``, ``t.c``).
        final: Abbreviations that may end a sentence (``vb``, ``vs``). Their
            period ends the sentence only when the next word is capitalized.
    """

    nonfinal: frozenset[str] = field(default_factory=frozenset)
    final: frozenset[str] = field(default_factory=frozenset)

    def __contains__(self, abbr: object) -> bool:
        if not isinstance(abbr, str):
            return False
        key = _clean(abbr)
        return key in self.nonfinal or key in self.final

    def extend(self, nonfinal: Iterable[str] = (), final: Iterable[str] = ()) -> Abbreviations:
        """Return a new set with extra abbreviations added.

        Args:
            nonfinal: Abbreviations that never end a sentence.
            final: Abbreviations that may end a sentence.

        Returns:
            A new :class:`Abbreviations` instance; ``self`` is not modified.
        """
        return Abbreviations(
            nonfinal=self.nonfinal | {_clean(a) for a in nonfinal},
            final=self.final | {_clean(a) for a in final},
        )

    @classmethod
    def from_lines(cls, lines: Iterable[str]) -> Abbreviations:
        """Parse the ``abbreviations.txt`` format.

        Args:
            lines: Lines with ``[nonfinal]`` / ``[final]`` section headers,
                one abbreviation per line and ``#`` comments.

        Returns:
            The parsed abbreviation set.

        Raises:
            ValueError: If an abbreviation appears before any section header or
                an unknown section is used.
        """
        sections: dict[str, set[str]] = {"nonfinal": set(), "final": set()}
        current: set[str] | None = None
        for raw in lines:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                name = line[1:-1].strip()
                if name not in sections:
                    raise ValueError(f"Unknown abbreviation section: {line}")
                current = sections[name]
                continue
            if current is None:
                raise ValueError(f"Abbreviation before section header: {line!r}")
            current.add(_clean(line))
        return cls(nonfinal=frozenset(sections["nonfinal"]), final=frozenset(sections["final"]))


@lru_cache(maxsize=1)
def load_abbreviations() -> Abbreviations:
    """Load the bundled Turkish abbreviation dictionary.

    Returns:
        The default :class:`Abbreviations` (cached after the first call).
    """
    data = resources.files("turkrag.text").joinpath("data/abbreviations.txt")
    return Abbreviations.from_lines(data.read_text(encoding="utf-8").splitlines())
