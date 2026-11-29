import pytest

pytest.importorskip("zemberek")

from turkrag.stem import ZemberekStemmer

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def zemberek() -> ZemberekStemmer:
    return ZemberekStemmer()


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("kitaplarımızdan", "kitap"),
        ("kitabı", "kitap"),  # consonant mutation, Snowball also handles this one
        ("nehri", "nehir"),  # vowel drop: Snowball gives "nehri"
        ("uzunluğu", "uzunluk"),
        ("istanbulda", "istanbul"),
        ("türkiye", "türkiye"),  # Snowball gives "türki"
        ("gidiyorum", "gitmek"),
        ("xyzqw", "xyzqw"),  # unknown word
    ],
)
def test_lemmas(zemberek: ZemberekStemmer, word: str, expected: str) -> None:
    assert zemberek(word) == expected


def test_stem_mode() -> None:
    assert ZemberekStemmer(mode="stem")("gidiyorum") == "gid"


def test_invalid_mode() -> None:
    with pytest.raises(ValueError, match="mode"):
        ZemberekStemmer(mode="kok")  # type: ignore[arg-type]
