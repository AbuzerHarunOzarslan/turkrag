"""Text normalization for Turkish documents and queries.

Two levels are provided:

* :func:`normalize` cleans text but keeps it readable (it is safe to show the
  result to users or to feed it to an LLM).
* :func:`search_key` produces an aggressive matching key (lowercase, no
  circumflex, single spaces) for lexical search such as BM25.
"""

from __future__ import annotations

import re
import unicodedata

from turkrag.text.casing import lower_tr

__all__ = ["normalize", "search_key", "strip_circumflex"]

_CIRCUMFLEX_MAP = str.maketrans(
    {
        "â": "a",
        "Â": "A",
        "î": "i",
        "Î": "İ",
        "û": "u",
        "Û": "U",
        "ô": "o",
        "Ô": "O",
    }
)

_QUOTE_MAP = str.maketrans(
    {
        "‘": "'",  # ‘
        "’": "'",  # ’
        "ʼ": "'",  # ʼ
        "`": "'",  # `
        "´": "'",  # ´
        "“": '"',  # “
        "”": '"',  # ”
        "„": '"',  # „
        "«": '"',  # «
        "»": '"',  # »
    }
)

# Characters that are invisible but break token matching.
_INVISIBLE_RE = re.compile("[\u00ad\u200b\u200c\u200d\u2060\ufeff]")
_HSPACE_RE = re.compile(r"[^\S\n]+")  # whitespace except newline
_SPACE_BEFORE_NL_RE = re.compile(r" *\n *")
_MANY_NL_RE = re.compile(r"\n{3,}")
_ANY_SPACE_RE = re.compile(r"\s+")


def strip_circumflex(text: str) -> str:
    """Replace circumflexed vowels with their plain forms (``kâr`` -> ``kar``).

    Args:
        text: Input text.

    Returns:
        Text without circumflex accents. ``Î`` maps to ``İ`` because ``î`` is a
        dotted vowel in Turkish.
    """
    return text.translate(_CIRCUMFLEX_MAP)


def normalize(
    text: str,
    *,
    lowercase: bool = False,
    strip_circumflex: bool = False,
    unify_quotes: bool = True,
    collapse_whitespace: bool = True,
) -> str:
    """Clean text while keeping it human-readable.

    Steps, in order: Unicode NFC composition, removal of invisible characters
    (soft hyphen, zero-width spaces, BOM), optional quote unification, optional
    whitespace collapsing (paragraph breaks are kept as a single blank line),
    optional circumflex stripping and optional Turkish-aware lowercasing.

    Args:
        text: Input text.
        lowercase: Apply :func:`turkrag.text.lower_tr`.
        strip_circumflex: Replace ``â, î, û`` with ``a, i, u``.
        unify_quotes: Map typographic quotes and apostrophes to ``'`` and ``"``.
        collapse_whitespace: Collapse runs of spaces/tabs, trim lines and keep at
            most one empty line between paragraphs.

    Returns:
        The normalized text.

    Examples:
        >>> normalize("Hâlâ  “kâr”  ediyor.", strip_circumflex=True)
        'Hala "kar" ediyor.'
    """
    text = unicodedata.normalize("NFC", text)
    text = _INVISIBLE_RE.sub("", text)
    if unify_quotes:
        text = text.translate(_QUOTE_MAP)
    if collapse_whitespace:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = _HSPACE_RE.sub(" ", text)
        text = _SPACE_BEFORE_NL_RE.sub("\n", text)
        text = _MANY_NL_RE.sub("\n\n", text)
        text = text.strip()
    if strip_circumflex:
        text = text.translate(_CIRCUMFLEX_MAP)
    if lowercase:
        text = lower_tr(text)
    return text


def search_key(text: str) -> str:
    r"""Build an aggressive matching key for lexical search.

    The key is lowercased with Turkish rules, has no circumflex accents, unified
    quotes and all whitespace (including newlines) collapsed to single spaces.

    Args:
        text: Input text.

    Returns:
        The search key.

    Examples:
        >>> search_key("  KÂR\nİSTANBUL’da ")
        "kar istanbul'da"
    """
    text = normalize(text, lowercase=True, strip_circumflex=True)
    return _ANY_SPACE_RE.sub(" ", text).strip()
