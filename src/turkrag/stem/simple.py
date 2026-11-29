"""Dependency-free stemmers: identity and fixed-length prefix."""

from __future__ import annotations

from turkrag.stem.base import Stemmer, register_stemmer

__all__ = ["IdentityStemmer", "PrefixStemmer"]


@register_stemmer("none")
class IdentityStemmer(Stemmer):
    """Return words unchanged. Useful as a benchmark baseline.

    Examples:
        >>> IdentityStemmer()("kitaplarımızdan")
        'kitaplarımızdan'
    """

    def __init__(self) -> None:
        super().__init__(cache_size=0)

    def stem(self, word: str) -> str:
        """Return ``word`` unchanged.

        Args:
            word: Input word.

        Returns:
            The same word.
        """
        return word


@register_stemmer("prefix")
class PrefixStemmer(Stemmer):
    """Truncate words to their first ``length`` characters.

    Fixed-prefix truncation ("F5") is a surprisingly strong baseline for
    Turkish information retrieval, because Turkish is almost purely suffixing.

    Args:
        length: Number of characters to keep.

    Examples:
        >>> PrefixStemmer(length=5)("kitaplarımızdan")
        'kitap'
    """

    def __init__(self, length: int = 5) -> None:
        super().__init__()
        if length <= 0:
            raise ValueError(f"length must be positive, got {length}")
        self.length = length

    def stem(self, word: str) -> str:
        """Return the first ``length`` characters of ``word``.

        Args:
            word: Input word.

        Returns:
            The truncated word.
        """
        return word[: self.length]

    def __repr__(self) -> str:
        return f"PrefixStemmer(length={self.length})"
