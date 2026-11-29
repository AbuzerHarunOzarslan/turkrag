"""Dictionary-based morphological stemmer backed by ``zemberek-python`` (optional)."""

from __future__ import annotations

from typing import Any, Literal

from turkrag.stem.base import Stemmer, register_stemmer
from turkrag.text.casing import lower_tr

__all__ = ["ZemberekStemmer"]

_MORPHOLOGY: Any = None


def _load_morphology() -> Any:
    """Load and cache the (slow to build, ~5 s) Zemberek morphology."""
    global _MORPHOLOGY  # noqa: PLW0603 - process-wide cache of a heavy object
    if _MORPHOLOGY is None:
        try:
            from zemberek import TurkishMorphology  # noqa: PLC0415 - optional dependency
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "ZemberekStemmer needs the optional dependency: pip install 'turkrag[zemberek]'"
            ) from exc
        _MORPHOLOGY = TurkishMorphology.create_with_defaults()
    return _MORPHOLOGY


@register_stemmer("zemberek")
class ZemberekStemmer(Stemmer):
    """Morphological analysis with Zemberek.

    More accurate than Snowball (it knows consonant mutation: ``kitabı`` ->
    ``kitap``, ``nehri`` -> ``nehir``) but much slower and heavier. Install with
    ``pip install "turkrag[zemberek]"``.

    Word-level analysis is ambiguous; this stemmer prefers common-word lemmas
    over proper nouns (``nehri`` -> ``nehir``, not the name ``Nehri``) and keeps a
    word unchanged when it is itself a lemma. Unknown words are returned unchanged.

    Args:
        mode: ``"lemma"`` (dictionary form, e.g. ``gitmek``) or ``"stem"``
            (surface stem, e.g. ``gid``).
        cache_size: Maximum number of cached words.
    """

    def __init__(self, mode: Literal["lemma", "stem"] = "lemma", cache_size: int = 200_000) -> None:
        super().__init__(cache_size=cache_size)
        if mode not in ("lemma", "stem"):
            raise ValueError(f"mode must be 'lemma' or 'stem', got {mode!r}")
        self.mode = mode
        self._morphology = _load_morphology()

    def stem(self, word: str) -> str:
        """Return the Zemberek lemma (or stem) of ``word``.

        Args:
            word: Lowercase input word.

        Returns:
            The lowercase lemma/stem, or ``word`` if Zemberek does not know it.
        """
        analyses = list(self._morphology.analyze(word))
        if not analyses:
            return word
        if self.mode == "stem":
            return lower_tr(str(analyses[0].get_stem()))
        lemmas = [str(a.item.lemma) for a in analyses]
        common = [lemma for lemma in lemmas if lemma[:1].islower()]
        if word in common:
            return word
        if common:
            return common[0]
        proper = [lower_tr(lemma) for lemma in lemmas]
        return word if word in proper else proper[0]

    def __repr__(self) -> str:
        return f"ZemberekStemmer(mode={self.mode!r})"
