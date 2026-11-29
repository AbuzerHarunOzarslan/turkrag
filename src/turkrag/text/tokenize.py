"""Word tokenization for Turkish lexical search."""

from __future__ import annotations

import re

from turkrag.text.normalize import normalize

__all__ = ["tokenize"]

# A number (with optional thousand/decimal separators) or a run of letters/digits,
# optionally followed by an apostrophe suffix such as "Türkiye'nin".
_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*(?:'[^\W_]+)?|[^\W_]+(?:'[^\W_]+)?")


def tokenize(
    text: str,
    *,
    lowercase: bool = True,
    strip_circumflex: bool = True,
    keep_apostrophe_suffix: bool = False,
) -> list[str]:
    """Split text into word tokens.

    In Turkish, an apostrophe separates a proper noun from its inflectional
    suffixes (``Türkiye'nin``, ``2023'te``). By default the suffix is dropped so
    that ``Türkiye'nin`` and ``Türkiye'de`` both produce ``türkiye``.

    Args:
        text: Input text.
        lowercase: Lowercase with Turkish rules.
        strip_circumflex: Replace ``â, î, û`` with ``a, i, u``.
        keep_apostrophe_suffix: Keep ``türkiye'nin`` as one token instead of
            reducing it to ``türkiye``.

    Returns:
        List of tokens. Punctuation is discarded.

    Examples:
        >>> tokenize("Türkiye'nin en uzun nehri Kızılırmak'tır.")
        ['türkiye', 'en', 'uzun', 'nehri', 'kızılırmak']
    """
    text = normalize(text, lowercase=lowercase, strip_circumflex=strip_circumflex)
    tokens = _TOKEN_RE.findall(text)
    if keep_apostrophe_suffix:
        return tokens
    return [tok.split("'", 1)[0] for tok in tokens]
