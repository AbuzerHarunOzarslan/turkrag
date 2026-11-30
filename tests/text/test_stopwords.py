from turkrag.text import load_stopwords


def test_bundled_stopwords_are_loaded() -> None:
    words = load_stopwords()
    assert "ve" in words
    assert "ile" in words
    assert "kitap" not in words


def test_load_stopwords_is_cached() -> None:
    assert load_stopwords() is load_stopwords()


def test_numbers_and_content_words_are_not_stopwords() -> None:
    words = load_stopwords()
    for word in ("on", "üç", "otuz", "kırk", "yüz", "sandan", "yattığı", "müsait"):
        assert word not in words


def test_bundled_stopwords_have_no_duplicates() -> None:
    words = load_stopwords()
    assert len(words) == len(set(words))
