"""Turkish stopword list used by bag-of-words retrievers."""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

from turkrag.text.tokenize import tokenize

__all__ = ["load_stopwords"]


@lru_cache(maxsize=1)
def load_stopwords() -> frozenset[str]:
    """Load the bundled Turkish stopword list.

    Returns:
        Lowercased, tokenized stopwords. The result is cached after the first call.
    """
    data = resources.files("turkrag.text").joinpath("data/stopwords.txt")
    return frozenset(
        token
        for line in data.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
        for token in tokenize(line)
    )
