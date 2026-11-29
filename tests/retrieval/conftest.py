import hashlib
from collections.abc import Sequence

import numpy as np
import pytest

from turkrag.text import tokenize

DIM = 256


class TrigramEmbedder:
    """Deterministic, download-free embedder: hashed character trigrams of stems.

    Words sharing a prefix ("nehir", "nehri", "nehirleri") get similar vectors,
    which is enough to test the vector and hybrid plumbing.
    """

    def __init__(self) -> None:
        self.document_calls = 0
        self.query_calls = 0

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        for tok in tokenize(text):
            padded = f"#{tok}#"
            for i in range(len(padded) - 2):
                h = int(hashlib.md5(padded[i : i + 3].encode()).hexdigest(), 16)
                v[h % DIM] += 1.0
        return v

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.document_calls += 1
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        self.query_calls += 1
        return self._vec(text)


@pytest.fixture
def embedder() -> TrigramEmbedder:
    return TrigramEmbedder()


DOCS = [
    "Kızılırmak, Türkiye'nin en uzun nehridir ve 1355 km uzunluğundadır.",
    "Ankara, 1923'ten beri Türkiye Cumhuriyeti'nin başkentidir.",
    "Van Gölü, Türkiye'nin en büyük gölüdür.",
    "Kitaplarımızdan birini kütüphanede kaybettik.",
    "Ağrı Dağı, Türkiye'nin en yüksek dağıdır.",
]


@pytest.fixture
def docs() -> list[str]:
    return list(DOCS)
