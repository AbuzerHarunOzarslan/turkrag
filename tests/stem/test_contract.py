"""Behaviour every registered stemmer must satisfy.

New stemmers are picked up automatically through the registry.
"""

import importlib.util

import pytest

from turkrag.stem import Stemmer, get_stemmer, stemmers

WORDS = [
    "kitap",
    "kitaplarımızdan",
    "çekoslovakyalılaştıramadıklarımızdanmışsınızcasına",
    "ışık",
    "istanbul",
    "gidiyorum",
    "a",
    "2023",
]

OPTIONAL_DEPENDENCIES = {"zemberek": "zemberek"}


def _available() -> list[str]:
    names = []
    for name in stemmers.names():
        module = OPTIONAL_DEPENDENCIES.get(name)
        if module and importlib.util.find_spec(module) is None:
            continue
        if name == "upper-demo":  # registered by a doctest
            continue
        names.append(name)
    return names


@pytest.fixture(scope="module", params=_available())
def stemmer(request: pytest.FixtureRequest) -> Stemmer:
    if request.param in OPTIONAL_DEPENDENCIES:
        request.applymarker(pytest.mark.slow)
    return get_stemmer(request.param)


@pytest.mark.parametrize("word", WORDS)
def test_returns_non_empty_string(stemmer: Stemmer, word: str) -> None:
    result = stemmer(word)
    assert isinstance(result, str)
    assert result


@pytest.mark.parametrize("word", WORDS)
def test_deterministic(stemmer: Stemmer, word: str) -> None:
    assert stemmer(word) == stemmer(word)


def test_never_longer_than_input_for_inflected_word(stemmer: Stemmer) -> None:
    # Lemmatizers may add an infinitive suffix to verbs, but not to plain nouns.
    assert len(stemmer("kitaplarımızdan")) <= len("kitaplarımızdan")


def test_analyze_tokenizes_and_stems(stemmer: Stemmer) -> None:
    out = stemmer.analyze("Kitaplarımızdan birini okudum.")
    assert len(out) == 3
    assert all(isinstance(s, str) and s for s in out)


def test_has_registered_name(stemmer: Stemmer) -> None:
    assert stemmer.name in stemmers
