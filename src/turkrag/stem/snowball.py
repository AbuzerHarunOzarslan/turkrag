"""Snowball (Porter-style) Turkish stemmer, the default."""

from __future__ import annotations

import snowballstemmer

from turkrag.stem.base import Stemmer, register_stemmer

__all__ = ["SnowballStemmer"]


@register_stemmer("snowball")
class SnowballStemmer(Stemmer):
    """Turkish Snowball stemmer from the ``snowballstemmer`` package.

    Fast, rule-based and lightweight; it removes inflectional suffixes but does
    not use a dictionary, so stems are not always real words (``türkiye`` ->
    ``türki``).

    Examples:
        >>> SnowballStemmer()("kitaplarımızdan")
        'kitap'
    """

    def __init__(self, cache_size: int = 100_000) -> None:
        super().__init__(cache_size=cache_size)
        self._stemmer = snowballstemmer.stemmer("turkish")

    def stem(self, word: str) -> str:
        """Stem a lowercase Turkish word.

        Args:
            word: Input word.

        Returns:
            The Snowball stem.
        """
        result: str = self._stemmer.stemWord(word)
        return result
