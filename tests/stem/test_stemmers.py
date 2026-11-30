import pytest

from turkrag.stem import (
    IdentityStemmer,
    PrefixStemmer,
    SnowballStemmer,
    Stemmer,
    get_stemmer,
    register_stemmer,
    stemmers,
)


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("kitaplarımızdan", "kitap"),
        ("kitabı", "kitap"),
        ("evlerimizde", "ev"),
        ("hastanelerimizdeki", "hastane"),
        ("araştırmalarımızdakilerden", "araştırma"),
        ("istanbulda", "istanbul"),
        ("nehirleri", "nehir"),
    ],
)
def test_snowball_turkish(word: str, expected: str) -> None:
    assert SnowballStemmer()(word) == expected


def test_snowball_protected_words() -> None:
    stemmer = SnowballStemmer(protected_words={"türkiye", "özel"})
    assert stemmer("türkiye") == "türkiye"
    assert stemmer("özel") == "özel"
    assert stemmer("kitaplarımızdan") == "kitap"


def test_snowball_protected_words_capitalized() -> None:
    stemmer = SnowballStemmer(protected_words={"İstanbul", "TÜRKİYE"})
    assert stemmer("istanbul") == "istanbul"
    assert stemmer("türkiye") == "türkiye"


def test_snowball_default_protected_words_empty() -> None:
    stemmer = SnowballStemmer()
    assert stemmer.protected_words == frozenset()
    assert stemmer("türkiye") == "türki"


def test_prefix_stemmer() -> None:
    assert PrefixStemmer()("kitaplarımızdan") == "kitap"
    assert PrefixStemmer(length=3)("evlerimiz") == "evl"
    assert PrefixStemmer()("ev") == "ev"
    with pytest.raises(ValueError, match="positive"):
        PrefixStemmer(length=0)


def test_identity_stemmer() -> None:
    assert IdentityStemmer()("kitaplarımızdan") == "kitaplarımızdan"


def test_get_stemmer_resolution() -> None:
    assert isinstance(get_stemmer("snowball"), SnowballStemmer)
    assert isinstance(get_stemmer("SNOWBALL"), SnowballStemmer)
    assert isinstance(get_stemmer(None), IdentityStemmer)
    instance = PrefixStemmer(4)
    assert get_stemmer(instance) is instance
    assert get_stemmer("prefix", length=4).length == 4  # type: ignore[attr-defined]
    with pytest.raises(KeyError, match="Available"):
        get_stemmer("yok-boyle-bir-sey")


def test_cache_is_used_and_bounded() -> None:
    calls: list[str] = []

    class Counting(Stemmer):
        def stem(self, word: str) -> str:
            calls.append(word)
            return word[:2]

    s = Counting(cache_size=1)
    assert s("abc") == "ab"
    assert s("abc") == "ab"
    assert s("xyz") == "xy"
    assert s("xyz") == "xy"
    assert calls == ["abc", "xyz", "xyz"]


def test_empty_stem_falls_back_to_word() -> None:
    class Empty(Stemmer):
        def stem(self, word: str) -> str:
            return ""

    assert Empty()("kitap") == "kitap"


def test_register_custom_stemmer() -> None:
    @register_stemmer("test-first-two")
    class FirstTwo(Stemmer):
        def stem(self, word: str) -> str:
            return word[:2]

    try:
        assert FirstTwo.name == "test-first-two"
        assert get_stemmer("test-first-two")("kitap") == "ki"
    finally:
        stemmers._classes.pop("test-first-two")


def test_register_name_conflict() -> None:
    with pytest.raises(ValueError, match="already registered"):

        @register_stemmer("snowball")
        class Other(Stemmer):
            def stem(self, word: str) -> str:
                return word
