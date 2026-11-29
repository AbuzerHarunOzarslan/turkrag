import pytest

from turkrag.text import tokenize


def test_basic() -> None:
    assert tokenize("Türkiye'nin en uzun nehri Kızılırmak'tır.") == [
        "türkiye",
        "en",
        "uzun",
        "nehri",
        "kızılırmak",
    ]


def test_keep_apostrophe_suffix() -> None:
    assert tokenize("Türkiye’nin", keep_apostrophe_suffix=True) == ["türkiye'nin"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3,5 milyon", ["3,5", "milyon"]),
        ("1.000.000 kişi", ["1.000.000", "kişi"]),
        ("2023'te", ["2023"]),
        ("IĞDIR'a", ["ığdır"]),
        ("Hâlâ", ["hala"]),
        ("e-posta_adresi", ["e", "posta", "adresi"]),
        ("", []),
    ],
)
def test_cases(text: str, expected: list[str]) -> None:
    assert tokenize(text) == expected


def test_case_and_circumflex_preserved_when_disabled() -> None:
    assert tokenize("Kâr", lowercase=False, strip_circumflex=False) == ["Kâr"]
