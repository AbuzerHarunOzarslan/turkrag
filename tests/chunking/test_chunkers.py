import itertools
import json

import pytest

from turkrag.chunking import (
    Chunk,
    Chunker,
    MarkdownHeaderChunker,
    ParagraphChunker,
    SemanticChunker,
    SentenceChunker,
    WindowChunker,
    chunkers,
    get_chunker,
)
from turkrag.text import SentenceSplitter

from ..retrieval.conftest import TrigramEmbedder

CONFIGS = [
    SentenceChunker(max_chars=50),
    SentenceChunker(max_chars=200),
    SentenceChunker(max_chars=200, overlap_sentences=1),
    SentenceChunker(max_chars=400, overlap_sentences=2),
    SentenceChunker(max_chars=10_000),
    ParagraphChunker(max_chars=50),
    ParagraphChunker(max_chars=300),
    ParagraphChunker(max_chars=300, overlap_sentences=1),
    ParagraphChunker(max_chars=10_000),
    MarkdownHeaderChunker(max_chars=300),
    WindowChunker(window_sentences=1, overlap_sentences=0),
    WindowChunker(window_sentences=3, overlap_sentences=1),
    WindowChunker(window_sentences=4, overlap_sentences=3),
    WindowChunker(window_sentences=5, overlap_sentences=2, max_chars=250),
    SemanticChunker(embedder=TrigramEmbedder(), threshold=0.5),
]


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    return list(SentenceSplitter().spans(text))


# ------------------------------------------------------------------ shared contract


@pytest.mark.parametrize("chunker", CONFIGS, ids=repr)
def test_chunks_are_exact_slices(chunker: Chunker, turkish_doc: str) -> None:
    for chunk in chunker.chunk(turkish_doc):
        assert chunk.text == turkish_doc[chunk.start : chunk.end]
        assert chunk.text == chunk.text.strip()


@pytest.mark.parametrize("chunker", CONFIGS, ids=repr)
def test_never_cuts_a_sentence(chunker: Chunker, turkish_doc: str) -> None:
    spans = _sentence_spans(turkish_doc)
    starts = {s for s, _ in spans}
    ends = {e for _, e in spans}
    for chunk in chunker.chunk(turkish_doc):
        assert chunk.start in starts, chunk.text
        assert chunk.end in ends, chunk.text


@pytest.mark.parametrize("chunker", CONFIGS, ids=repr)
def test_every_sentence_is_covered(chunker: Chunker, turkish_doc: str) -> None:
    chunks = chunker.chunk(turkish_doc)
    for start, end in _sentence_spans(turkish_doc):
        assert any(c.start <= start and end <= c.end for c in chunks)


@pytest.mark.parametrize("chunker", CONFIGS, ids=repr)
def test_chunks_are_ordered_and_progress(chunker: Chunker, turkish_doc: str) -> None:
    chunks = chunker.chunk(turkish_doc)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    for prev, cur in itertools.pairwise(chunks):
        assert cur.start > prev.start
        assert cur.end > prev.end


@pytest.mark.parametrize("chunker", CONFIGS, ids=repr)
def test_max_chars_is_respected_unless_single_sentence(chunker: Chunker, turkish_doc: str) -> None:
    limit = getattr(chunker, "max_chars", None)
    if limit is None:
        pytest.skip("no size limit")
    for chunk in chunker.chunk(turkish_doc):
        if chunk.metadata["n_sentences"] > 1:
            assert len(chunk) <= limit


@pytest.mark.parametrize("chunker", CONFIGS, ids=repr)
@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_empty_input(chunker: Chunker, text: str) -> None:
    assert chunker.chunk(text) == []


@pytest.mark.parametrize("chunker", CONFIGS, ids=repr)
def test_split_returns_strings(chunker: Chunker, turkish_doc: str) -> None:
    assert chunker.split(turkish_doc) == [c.text for c in chunker.chunk(turkish_doc)]


# ------------------------------------------------------------------ Turkish traps


def test_abbreviations_do_not_end_chunks(turkish_doc: str) -> None:
    # A one-sentence-per-chunk configuration exposes every sentence boundary.
    pieces = WindowChunker(window_sentences=1, overlap_sentences=0).split(turkish_doc)
    assert pieces[0].startswith("T.C. Sağlık Bakanlığı'ndan Prof. Dr. Ayşe Yılmaz")
    assert pieces[0].endswith("açıklama yaptı.")
    for piece in pieces:
        for bad_end in ("Dr.", "Prof.", "Doç.", "T.C.", "Cad.", "No.", "bkz.", "1.", "II."):
            assert not piece.endswith(bad_end), piece
    assert any("vb. katıldı." in p for p in pieces)


def test_quoted_sentence_stays_with_its_verb(turkish_doc: str) -> None:
    pieces = WindowChunker(window_sentences=1, overlap_sentences=0).split(turkish_doc)
    quoted = [p for p in pieces if "Çekoslovakyalılaştıramadıklarımızdanmışsınızcasına" in p]
    assert len(quoted) == 1
    assert quoted[0].startswith("Doç. Dr. Mehmet Öz")
    assert quoted[0].endswith('ilerliyoruz." dedi.')


def test_long_agglutinative_word_is_kept_whole() -> None:
    word = "muvaffakiyetsizleştiricileştiriveremeyebileceklerimizdenmişsinizcesine"
    text = f"Bu {word} bir örnektir. İkinci cümle."
    pieces = SentenceChunker(max_chars=20).split(text)
    assert pieces == [f"Bu {word} bir örnektir.", "İkinci cümle."]


def test_oversized_sentence_becomes_own_chunk() -> None:
    long_sentence = "Uzun " * 50 + "cümle."
    text = f"Kısa. {long_sentence} Son."
    pieces = SentenceChunker(max_chars=30).split(text)
    assert pieces == ["Kısa.", long_sentence, "Son."]


# ------------------------------------------------------------------ SentenceChunker


def test_sentence_chunker_packs_greedily() -> None:
    text = "Bir iki. Üç dört. Beş altı. Yedi."
    assert SentenceChunker(max_chars=17).split(text) == ["Bir iki. Üç dört.", "Beş altı. Yedi."]


def test_sentence_chunker_overlap() -> None:
    text = "Bir iki. Üç dört. Beş altı. Yedi."
    pieces = SentenceChunker(max_chars=18, overlap_sentences=1).split(text)
    assert pieces == ["Bir iki. Üç dört.", "Üç dört. Beş altı.", "Beş altı. Yedi."]


def test_sentence_chunker_drops_overlap_that_does_not_fit() -> None:
    long = "Y" + "y" * 19 + "."
    pieces = SentenceChunker(max_chars=21, overlap_sentences=1).split("Kısa. " + long)
    assert pieces == ["Kısa.", long]


def test_sentence_chunker_default_matches_target_api() -> None:
    chunker = SentenceChunker(max_chars=800, overlap_sentences=1)
    assert chunker.split("Türkiye'nin en uzun nehri Kızılırmak'tır.") == [
        "Türkiye'nin en uzun nehri Kızılırmak'tır."
    ]


# ------------------------------------------------------------------ ParagraphChunker


def test_paragraph_chunker_keeps_paragraphs(turkish_doc: str) -> None:
    pieces = ParagraphChunker(max_chars=400).split(turkish_doc)
    assert len(pieces) == 3
    assert pieces[0].startswith("T.C.")
    assert pieces[1].startswith("Bakanlık")
    assert pieces[2].startswith("II. Dünya")


def test_paragraph_chunker_merges_small_paragraphs() -> None:
    text = "Bir.\n\nİki.\n\nÜç."
    assert ParagraphChunker(max_chars=100).split(text) == [text]
    assert ParagraphChunker(max_chars=10).split(text) == ["Bir.\n\nİki.", "Üç."]


def test_paragraph_chunker_splits_oversized_paragraph_between_sentences() -> None:
    text = "Kısa paragraf.\n\nBir uzun cümle. İki uzun cümle. Üç uzun cümle."
    pieces = ParagraphChunker(max_chars=32).split(text)
    assert pieces == ["Kısa paragraf.", "Bir uzun cümle. İki uzun cümle.", "Üç uzun cümle."]


# ------------------------------------------------------------------ WindowChunker


def test_window_chunker_windows() -> None:
    text = "Bir. İki. Üç. Dört. Beş."
    assert WindowChunker(window_sentences=3, overlap_sentences=1).split(text) == [
        "Bir. İki. Üç.",
        "Üç. Dört. Beş.",
    ]


def test_window_chunker_no_redundant_tail() -> None:
    text = "Bir. İki. Üç. Dört."
    pieces = WindowChunker(window_sentences=3, overlap_sentences=2).split(text)
    assert pieces == ["Bir. İki. Üç.", "İki. Üç. Dört."]


def test_window_chunker_max_chars_shrinks_window() -> None:
    text = "Bir. İki. Üç. Dört."
    pieces = WindowChunker(window_sentences=3, overlap_sentences=0, max_chars=9).split(text)
    assert pieces == ["Bir. İki.", "Üç. Dört."]


def test_window_chunker_metadata() -> None:
    chunk = WindowChunker(window_sentences=2, overlap_sentences=0).chunk("Bir. İki. Üç.")[0]
    assert isinstance(chunk, Chunk)
    assert chunk.metadata == {"chunker": "window", "n_sentences": 2}
    assert str(chunk) == "Bir. İki."


# ------------------------------------------------------------------ validation & registry


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SentenceChunker(max_chars=0),
        lambda: SentenceChunker(overlap_sentences=-1),
        lambda: ParagraphChunker(max_chars=-5),
        lambda: WindowChunker(window_sentences=0),
        lambda: WindowChunker(window_sentences=2, overlap_sentences=2),
        lambda: WindowChunker(max_chars=0),
    ],
)
def test_invalid_parameters(factory: object) -> None:
    with pytest.raises(ValueError):
        factory()  # type: ignore[operator]


def test_custom_length_function_limits_words() -> None:
    text = "Bir iki. Üç dört. Beş altı."
    words = lambda value: len(value.split())  # noqa: E731 - local test helper
    assert SentenceChunker(max_chars=2, length_function=words).split(text) == [
        "Bir iki.",
        "Üç dört.",
        "Beş altı.",
    ]
    assert ParagraphChunker(max_chars=4, length_function=words).split(text) == [
        "Bir iki. Üç dört.",
        "Beş altı.",
    ]


def test_length_function_is_keyword_only_and_in_repr() -> None:
    splitter = SentenceSplitter()
    # v0.1.0 positional order (max_chars, overlap_sentences, splitter) still works.
    assert SentenceChunker(100, 0, splitter).splitter is splitter
    assert ParagraphChunker(100, 0, splitter).splitter is splitter
    with pytest.raises(TypeError):
        SentenceChunker(100, 0, splitter, len)  # type: ignore[misc]

    def words(value: str) -> int:
        return len(value.split())

    assert repr(SentenceChunker()) == "SentenceChunker(max_chars=800, overlap_sentences=0)"
    assert "length_function=words" in repr(ParagraphChunker(length_function=words))


def test_semantic_chunk_splits_on_low_similarity() -> None:
    chunker = SemanticChunker(embedder=TrigramEmbedder(), threshold=0.5)
    text = "Cümle bir. Cümle iki. Tamamen farklı konu."
    chunks = chunker.chunk(text)
    assert len(chunks) == 2
    assert chunks[0].text == "Cümle bir. Cümle iki."
    assert chunks[1].text == "Tamamen farklı konu."


class ConstantEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def test_semantic_max_chars_starts_a_new_chunk() -> None:
    chunker = SemanticChunker(ConstantEmbedder(), threshold=0.5, max_chars=14)
    text = "Bir cümle. İki cümle. Üç cümle."
    assert [chunk.text for chunk in chunker.chunk(text)] == [
        "Bir cümle.",
        "İki cümle.",
        "Üç cümle.",
    ]


def test_semantic_single_sentence_and_empty_input() -> None:
    chunker = SemanticChunker(ConstantEmbedder())
    assert [chunk.text for chunk in chunker.chunk("Tek cümle.")] == ["Tek cümle."]
    assert chunker.chunk("") == []


def test_registry() -> None:
    assert {"sentence", "paragraph", "window", "markdown", "semantic"} <= set(chunkers.names())
    assert isinstance(get_chunker("Sentence", max_chars=100), SentenceChunker)
    with pytest.raises(KeyError, match="Available"):
        get_chunker("nope")


def test_custom_splitter_is_used() -> None:
    chunker = SentenceChunker(max_chars=10, splitter=SentenceSplitter(extra_abbreviations=["yön"]))
    assert chunker.split("Yön. Kurulu toplandı.") == ["Yön. Kurulu toplandı."]


def test_split_many() -> None:
    chunker = SentenceChunker(max_chars=100)
    assert chunker.split_many(["Bir.", "İki. Üç."]) == ["Bir.", "İki. Üç."]


def test_markdown_header_path_is_recorded() -> None:
    text = "# Başlık\nİçerik.\n## Alt\nDaha fazla."
    chunks = MarkdownHeaderChunker(max_chars=300).chunk(text)
    assert len(chunks) == 2
    assert [c.metadata["headings"] for c in chunks] == ["# Başlık", "# Başlık > ## Alt"]
    assert chunks[0].text.startswith("# Başlık")
    assert chunks[1].text.startswith("## Alt")


def test_markdown_ignores_headings_inside_fenced_code() -> None:
    text = "# Kurulum\n```bash\n# bağımlılıkları kur\npip install turkrag\n```\nMetin."
    chunks = MarkdownHeaderChunker(max_chars=300).chunk(text)
    assert [c.metadata["headings"] for c in chunks] == ["# Kurulum"]
    assert "# bağımlılıkları kur" in chunks[0].text


def test_markdown_text_before_first_heading_has_empty_path() -> None:
    text = "Giriş.\n# Başlık\nİçerik."
    chunks = MarkdownHeaderChunker(max_chars=300).chunk(text)
    assert [c.metadata["headings"] for c in chunks] == ["", "# Başlık"]


def test_markdown_heading_level_can_go_back_up() -> None:
    text = "# A\nA.\n## B\nB.\n# C\nC."
    chunks = MarkdownHeaderChunker(max_chars=300).chunk(text)
    assert [c.metadata["headings"] for c in chunks] == ["# A", "# A > ## B", "# C"]


@pytest.mark.parametrize(
    "metadata",
    [{}, {"chunker": "sentence", "n_sentences": 2, "tags": ["tarih", "İstanbul"]}],
    ids=["empty", "non-empty"],
)
def test_chunk_dict_round_trip(metadata: dict[str, object]) -> None:
    chunk = Chunk(text="Dr. Ali geldi. Gitti.", start=3, end=24, index=1, metadata=metadata)
    data = chunk.to_dict()
    assert data == {
        "text": "Dr. Ali geldi. Gitti.",
        "start": 3,
        "end": 24,
        "index": 1,
        "metadata": metadata,
    }
    assert Chunk.from_dict(data) == chunk
    assert json.loads(json.dumps(data)) == data


def test_chunk_dict_does_not_share_metadata() -> None:
    chunk = Chunk(text="Bir.", start=0, end=4, index=0, metadata={"n_sentences": 1})
    data = chunk.to_dict()
    data["metadata"]["n_sentences"] = 99
    assert chunk.metadata == {"n_sentences": 1}
    restored = Chunk.from_dict(data)
    data["metadata"]["n_sentences"] = 1
    assert restored.metadata == {"n_sentences": 99}


def test_chunk_from_dict_without_metadata() -> None:
    chunk = Chunk.from_dict({"text": "Bir.", "start": 0, "end": 4, "index": 0})
    assert chunk == Chunk(text="Bir.", start=0, end=4, index=0)
