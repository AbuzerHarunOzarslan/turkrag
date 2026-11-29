import pytest

from turkrag.text import capitalize_tr, lower_tr, upper_tr


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("IŞIK", "ışık"),
        ("İSTANBUL", "istanbul"),
        ("IĞDIR", "ığdır"),
        ("İzmir ve Isparta", "izmir ve ısparta"),
        ("I\u0307STANBUL", "istanbul"),  # decomposed dotted capital I
        ("ÇĞÖŞÜ", "çğöşü"),
        ("abc", "abc"),
        ("", ""),
    ],
)
def test_lower_tr(text: str, expected: str) -> None:
    assert lower_tr(text) == expected


def test_lower_tr_never_produces_combining_dot() -> None:
    assert "\u0307" not in lower_tr("İİİ")
    assert len(lower_tr("İ")) == 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("istanbul", "İSTANBUL"),
        ("ışık", "IŞIK"),
        ("çiğköfte", "ÇİĞKÖFTE"),
        ("", ""),
    ],
)
def test_upper_tr(text: str, expected: str) -> None:
    assert upper_tr(text) == expected


@pytest.mark.parametrize("word", ["İstanbul", "ılık", "Iğdır", "şişli", "Ödemiş"])
def test_roundtrip(word: str) -> None:
    assert lower_tr(upper_tr(word)) == lower_tr(word)


def test_capitalize_tr() -> None:
    assert capitalize_tr("iSTANBUL") == "İstanbul"
    assert capitalize_tr("ILIK") == "Ilık"
    assert capitalize_tr("") == ""
