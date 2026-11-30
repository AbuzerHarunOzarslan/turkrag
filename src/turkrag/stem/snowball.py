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

    Args:
        cache_size: Maximum number of cached words (0 disables the cache).
        protected_words: Optional set of words that should not be stemmed.

    Examples:
        >>> SnowballStemmer()("kitaplarımızdan")
        'kitap'
        >>> SnowballStemmer(protected_words={"türkiye"})("türkiye")
        'türkiye'
    """

    def __init__(
        self,
        cache_size: int = 100_000,
        protected_words: set[str] | None = None,
    ) -> None:
        super().__init__(cache_size=cache_size)
        self._stemmer = snowballstemmer.stemmer("turkish")
        self.protected_words: set[str] = set(protected_words) if protected_words is not None else set()

    def stem(self, word: str) -> str:
        """Stem a lowercase Turkish word.

        Args:
            word: Input word.

        Returns:
            The Snowball stem, or the word unchanged if protected.
        """
        if word in self.protected_words:
            return word
        result: str = self._stemmer.stemWord(word)
        return result
