"""Turkish text utilities: casing, normalization, tokenization, sentence splitting.

This module has no third-party dependencies.

Examples:
    >>> from turkrag.text import lower_tr, split_sentences
    >>> lower_tr("IĞDIR")
    'ığdır'
    >>> split_sentences("Dr. Ayşe geldi. Toplantı başladı.")
    ['Dr. Ayşe geldi.', 'Toplantı başladı.']
"""

from __future__ import annotations

from turkrag.text.abbreviations import Abbreviations, load_abbreviations
from turkrag.text.casing import capitalize_tr, lower_tr, upper_tr
from turkrag.text.normalize import normalize, search_key, strip_circumflex
from turkrag.text.sentences import SentenceSplitter, split_sentences
from turkrag.text.stopwords import load_stopwords
from turkrag.text.tokenize import tokenize

__all__ = [
    "Abbreviations",
    "SentenceSplitter",
    "capitalize_tr",
    "load_abbreviations",
    "load_stopwords",
    "lower_tr",
    "normalize",
    "search_key",
    "split_sentences",
    "strip_circumflex",
    "tokenize",
    "upper_tr",
]
