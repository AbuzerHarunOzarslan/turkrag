"""Turkish-aware case conversion.

Python's built-in ``str.lower`` / ``str.upper`` follow language-neutral Unicode
rules, which are wrong for Turkish:

* ``"I".lower()`` gives ``"i"`` but Turkish expects ``"ı"`` (dotless i).
* ``"İ".lower()`` gives ``"i\u0307"`` (``i`` + U+0307 COMBINING DOT ABOVE), two code points.
* ``"i".upper()`` gives ``"I"`` but Turkish expects ``"İ"``.

The functions here apply the Turkish mappings first and then fall back to the
standard Unicode conversion for every other character.
"""

from __future__ import annotations

__all__ = ["capitalize_tr", "lower_tr", "upper_tr"]

_COMBINING_DOT_ABOVE = "\u0307"

_LOWER_MAP = str.maketrans({"I": "ı", "İ": "i"})
_UPPER_MAP = str.maketrans({"i": "İ", "ı": "I"})


def lower_tr(text: str) -> str:
    """Lowercase ``text`` using Turkish rules.

    Args:
        text: Input text.

    Returns:
        The lowercased text, where ``I`` becomes ``ı`` and ``İ`` becomes ``i``.

    Examples:
        >>> lower_tr("IŞIK İSTANBUL")
        'ışık istanbul'
    """
    # A decomposed "I" + COMBINING DOT ABOVE is a dotted capital I as well.
    text = text.replace("I" + _COMBINING_DOT_ABOVE, "i")
    return text.translate(_LOWER_MAP).lower()


def upper_tr(text: str) -> str:
    """Uppercase ``text`` using Turkish rules.

    Args:
        text: Input text.

    Returns:
        The uppercased text, where ``i`` becomes ``İ`` and ``ı`` becomes ``I``.

    Examples:
        >>> upper_tr("ışık istanbul")
        'IŞIK İSTANBUL'
    """
    return text.translate(_UPPER_MAP).upper()


def capitalize_tr(text: str) -> str:
    """Uppercase the first character and lowercase the rest, using Turkish rules.

    Args:
        text: Input text.

    Returns:
        The capitalized text.

    Examples:
        >>> capitalize_tr("iSTANBUL")
        'İstanbul'
    """
    if not text:
        return text
    return upper_tr(text[0]) + lower_tr(text[1:])
