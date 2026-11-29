import pytest

from turkrag.text import normalize, search_key, strip_circumflex


def test_nfc_composition() -> None:
    decomposed = "s\u0327ehir"  # s + combining cedilla
    assert normalize(decomposed) == "şehir"


def test_invisible_characters_removed() -> None:
    assert normalize("kitap\u00adlık\u200b") == "kitaplık"


def test_quotes_unified() -> None:
    assert normalize("Ankara’da “güzel” bir gün") == 'Ankara\'da "güzel" bir gün'


def test_quotes_kept_when_disabled() -> None:
    assert normalize("Ankara’da", unify_quotes=False) == "Ankara’da"


def test_whitespace_collapsed_but_paragraphs_kept() -> None:
    text = "  Bir   iki\t üç  \r\n\r\n\r\n\n Dört  "
    assert normalize(text) == "Bir iki üç\n\nDört"


def test_circumflex_kept_by_default() -> None:
    assert normalize("Hâlâ kâr ediyor") == "Hâlâ kâr ediyor"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("kâr", "kar"),
        ("hâlâ", "hala"),
        ("millî", "milli"),
        ("Âdem", "Adem"),
        ("Îmar", "İmar"),
        ("sükûn", "sükun"),
    ],
)
def test_strip_circumflex(text: str, expected: str) -> None:
    assert strip_circumflex(text) == expected
    assert normalize(text, strip_circumflex=True) == expected


def test_lowercase_option_uses_turkish_rules() -> None:
    assert normalize("IŞIK İLE", lowercase=True) == "ışık ile"


def test_search_key() -> None:
    assert search_key("  KÂR\nİSTANBUL’da ") == "kar istanbul'da"
    assert search_key("Hâlâ\n\nMİLLÎ") == "hala milli"
