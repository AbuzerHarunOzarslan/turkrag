import pytest

from turkrag.text import Abbreviations, load_abbreviations


def test_default_dictionary_loads() -> None:
    abbrs = load_abbreviations()
    assert "dr" in abbrs.nonfinal
    assert "vb" in abbrs.final
    assert "Dr." in abbrs
    assert "PROF" in abbrs
    assert "kitap" not in abbrs


def test_sections_do_not_overlap() -> None:
    abbrs = load_abbreviations()
    assert not abbrs.nonfinal & abbrs.final


def test_extend_returns_new_instance() -> None:
    base = load_abbreviations()
    extended = base.extend(nonfinal=["Tes."], final=["vsg"])
    assert "tes" in extended.nonfinal
    assert "vsg" in extended.final
    assert "tes" not in base.nonfinal


def test_from_lines_parses_format() -> None:
    abbrs = Abbreviations.from_lines(["# comment", "[nonfinal]", "Dr.", "", "[final]", "vb  # x"])
    assert abbrs.nonfinal == frozenset({"dr"})
    assert abbrs.final == frozenset({"vb"})


def test_from_lines_rejects_missing_header() -> None:
    with pytest.raises(ValueError, match="before section"):
        Abbreviations.from_lines(["dr"])


def test_from_lines_rejects_unknown_section() -> None:
    with pytest.raises(ValueError, match="Unknown"):
        Abbreviations.from_lines(["[other]"])
