"""Stemmer interface and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

from turkrag._registry import Registry
from turkrag.text.tokenize import tokenize

__all__ = ["Stemmer", "StemmerLike", "get_stemmer", "register_stemmer", "stemmers"]


class Stemmer(ABC):
    """Base class for stemmers.

    Subclasses implement :meth:`stem` for a single lowercase word. Results are
    cached per instance, because the same words repeat constantly in a corpus.

    Args:
        cache_size: Maximum number of cached words (0 disables the cache).
    """

    #: Registered name, set by :func:`register_stemmer`.
    name: str = ""

    def __init__(self, cache_size: int = 100_000) -> None:
        self._cache: dict[str, str] = {}
        self._cache_size = cache_size

    @abstractmethod
    def stem(self, word: str) -> str:
        """Return the stem of a single word.

        Args:
            word: A lowercase word without punctuation (as produced by
                :func:`turkrag.text.tokenize`).

        Returns:
            The stem. Must be non-empty for non-empty input.
        """

    def __call__(self, word: str) -> str:
        """Stem ``word`` with caching; an empty stem falls back to ``word``."""
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        result = self.stem(word) or word
        if len(self._cache) < self._cache_size:
            self._cache[word] = result
        return result

    def stem_tokens(self, tokens: Iterable[str]) -> list[str]:
        """Stem a sequence of tokens.

        Args:
            tokens: Lowercase tokens.

        Returns:
            Stems in the same order.
        """
        return [self(tok) for tok in tokens]

    def analyze(self, text: str) -> list[str]:
        """Tokenize ``text`` with :func:`turkrag.text.tokenize` and stem each token.

        Args:
            text: Raw text.

        Returns:
            Stems in order.
        """
        return self.stem_tokens(tokenize(text))

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


stemmers: Registry[Stemmer] = Registry("stemmer")


def register_stemmer(name: str) -> Any:
    """Class decorator that registers a :class:`Stemmer` under ``name``.

    Args:
        name: Short lowercase name, e.g. ``"snowball"``.

    Returns:
        The decorator.

    Examples:
        >>> @register_stemmer("upper-demo")
        ... class UpperStemmer(Stemmer):
        ...     def stem(self, word: str) -> str:
        ...         return word.upper()
        >>> get_stemmer("upper-demo")("kitap")
        'KITAP'
    """
    register = stemmers.register(name)

    def decorator(cls: type[Stemmer]) -> type[Stemmer]:
        cls.name = name.lower()
        return register(cls)

    return decorator


StemmerLike = str | Stemmer | None


def get_stemmer(stemmer: StemmerLike = "snowball", **kwargs: Any) -> Stemmer:
    """Resolve a stemmer from a name, an instance or ``None``.

    Args:
        stemmer: A registered name (``"snowball"``, ``"prefix"``, ``"zemberek"``,
            ``"none"``), a :class:`Stemmer` instance (returned as is) or ``None``
            (same as ``"none"``).
        **kwargs: Constructor arguments when ``stemmer`` is a name.

    Returns:
        A stemmer instance.
    """
    if isinstance(stemmer, Stemmer):
        return stemmer
    return stemmers.create(stemmer or "none", **kwargs)
