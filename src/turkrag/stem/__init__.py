"""Pluggable Turkish stemmers.

Built-in stemmers (select by name with :func:`get_stemmer`):

* ``"snowball"`` (default): fast rule-based Snowball stemmer.
* ``"prefix"``: keep the first N characters (default 5), a strong Turkish IR baseline.
* ``"zemberek"``: dictionary-based lemmatizer; needs ``turkrag[zemberek]``.
* ``"none"``: no stemming.

Examples:
    >>> from turkrag.stem import get_stemmer
    >>> get_stemmer("snowball").analyze("Kitaplarımızdan birini okudum.")
    ['kitap', 'bir', 'okudu']
"""

from __future__ import annotations

from turkrag.stem.base import Stemmer, StemmerLike, get_stemmer, register_stemmer, stemmers
from turkrag.stem.simple import IdentityStemmer, PrefixStemmer
from turkrag.stem.snowball import SnowballStemmer
from turkrag.stem.zemberek import ZemberekStemmer

__all__ = [
    "IdentityStemmer",
    "PrefixStemmer",
    "SnowballStemmer",
    "Stemmer",
    "StemmerLike",
    "ZemberekStemmer",
    "get_stemmer",
    "register_stemmer",
    "stemmers",
]
