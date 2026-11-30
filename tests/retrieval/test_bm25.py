import pytest

from turkrag.chunking import SentenceChunker
from turkrag.retrieval import BM25Retriever, SearchResult, retrievers
from turkrag.text import load_stopwords

DOCS = [
    "Kitaplarımızdan birini kütüphanede kaybettik.",
    "Kızılırmak, Türkiye'nin en uzun nehridir ve 1355 km uzunluğundadır.",
    "Ankara, 1923'ten beri Türkiye Cumhuriyeti'nin başkentidir.",
    "Hastanelerimizdeki yatak kapasitesi geçen yıl arttı.",
    "Bugün hava çok güzel, parka gidiyoruz.",
]


def test_stemming_matches_inflected_forms() -> None:
    results = BM25Retriever(DOCS).search("kitap", k=3)
    assert results[0].index == 0


def test_without_stemming_inflected_forms_do_not_match() -> None:
    results = BM25Retriever(DOCS, stemmer=None).search("kitap", k=3)
    assert results == []


def test_bundled_stopwords_are_removed_before_indexing() -> None:
    results = BM25Retriever(["ve ile elma", "armut"], stopwords=load_stopwords()).search("ve ile")
    assert results == []


@pytest.mark.parametrize(
    ("query", "expected_index"),
    [
        ("Türkiye'nin en uzun nehri hangisidir?", 1),
        ("TÜRKİYE'NİN BAŞKENTİ", 2),
        ("hastane yatakları", 3),
        ("Kitaplarımız nerede?", 0),
    ],
)
def test_turkish_queries(query: str, expected_index: int) -> None:
    assert BM25Retriever(DOCS).search(query, k=1)[0].index == expected_index


def test_results_are_sorted_and_limited() -> None:
    results = BM25Retriever(DOCS).search("Türkiye", k=2)
    assert len(results) == 2
    assert results[0].score >= results[1].score
    assert {r.index for r in results} == {1, 2}
    assert all(isinstance(r, SearchResult) for r in results)


def test_no_match_returns_empty() -> None:
    assert BM25Retriever(DOCS).search("xyzqw", k=5) == []
    assert BM25Retriever(DOCS).search("", k=5) == []
    assert BM25Retriever(DOCS).search("!!!", k=5) == []


def test_small_corpus_still_scores() -> None:
    # Classic Okapi IDF would be zero here (term in half the corpus).
    r = BM25Retriever(["elma armut", "elma kiraz"])
    assert len(r.search("elma", k=5)) == 2
    assert r.search("kiraz", k=5)[0].index == 1


def test_circumflex_and_case_insensitive() -> None:
    r = BM25Retriever(["Şirket bu yıl kâr etti.", "Kar yağdı."])
    assert {x.index for x in r.search("KAR", k=5)} == {0, 1}


def test_stopwords() -> None:
    r = BM25Retriever(["ve ve ve elma", "armut"], stopwords=["ve"])
    assert r.search("ve", k=5) == []
    assert r.analyze("Elma ve armut") == ["elma", "armut"]


def test_metadata_and_chunks() -> None:
    chunks = SentenceChunker(max_chars=25).chunk("Dr. Ali kitap okudu. Ayşe parka gitti.")
    r = BM25Retriever(chunks)
    hit = r.search("Ayşe", k=1)[0]
    assert hit.text == "Ayşe parka gitti."
    assert hit.metadata["start"] == chunks[1].start
    assert hit.metadata["chunker"] == "sentence"

    r2 = BM25Retriever(["a b", "c d"], metadatas=[{"id": "x"}, {"id": "y"}])
    assert r2.search("c", k=1)[0].metadata == {"id": "y"}


@pytest.mark.parametrize("variant", ["okapi", "l", "plus"])
def test_variants(variant: str) -> None:
    r = BM25Retriever(DOCS, variant=variant)  # type: ignore[arg-type]
    assert r.search("kitap", k=1)[0].index == 0


def test_validation() -> None:
    with pytest.raises(ValueError, match="empty"):
        BM25Retriever([])
    with pytest.raises(ValueError, match="metadata"):
        BM25Retriever(["a"], metadatas=[{}, {}])
    with pytest.raises(ValueError, match="variant"):
        BM25Retriever(["a"], variant="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="k must"):
        BM25Retriever(["a"]).search("a", k=0)


def test_all_empty_documents() -> None:
    assert BM25Retriever(["...", "!!!"]).search("elma") == []


def test_from_texts_and_registry() -> None:
    r = BM25Retriever.from_texts(DOCS, stemmer="prefix")
    assert isinstance(r, BM25Retriever)
    assert len(r) == len(DOCS)
    assert retrievers.get("bm25") is BM25Retriever


def test_search_many() -> None:
    out = BM25Retriever(DOCS).search_many(["kitap", "Ankara"], k=1)
    assert [r[0].index for r in out] == [0, 2]
