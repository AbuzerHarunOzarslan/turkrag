import numpy as np
import pytest

from turkrag.chunking import SentenceChunker
from turkrag.retrieval import (
    BM25Retriever,
    Embedder,
    HybridRetriever,
    SearchResult,
    VectorRetriever,
    get_embedder,
    known_prefixes,
    reciprocal_rank_fusion,
    retrievers,
    weighted_score_fusion,
)

from .conftest import TrigramEmbedder

# ------------------------------------------------------------------ embeddings


def test_fake_embedder_satisfies_protocol(embedder: TrigramEmbedder) -> None:
    assert isinstance(embedder, Embedder)
    assert get_embedder(embedder) is embedder


def test_get_embedder_rejects_other_types() -> None:
    with pytest.raises(TypeError, match="embedding_model"):
        get_embedder(42)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("intfloat/multilingual-e5-small", ("query: ", "passage: ")),
        ("intfloat/multilingual-e5-large-instruct", ("query: ", "passage: ")),
        ("intfloat/e5-base-v2", ("query: ", "passage: ")),
        ("BAAI/bge-m3", ("", "")),
        ("nomic-ai/nomic-embed-text-v1.5", ("search_query: ", "search_document: ")),
        ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ("", "")),
    ],
)
def test_known_prefixes(model: str, expected: tuple[str, str]) -> None:
    assert known_prefixes(model) == expected


# ------------------------------------------------------------------ VectorRetriever


def test_vector_search(docs: list[str], embedder: TrigramEmbedder) -> None:
    r = VectorRetriever(docs, embedding_model=embedder)
    results = r.search("Türkiye'nin en uzun nehri hangisidir?", k=3)
    assert len(results) == 3
    assert results[0].index == 0
    assert results[0].score >= results[1].score >= results[2].score
    assert -1.0001 <= results[0].score <= 1.0001


def test_vector_k_larger_than_corpus(docs: list[str], embedder: TrigramEmbedder) -> None:
    assert len(VectorRetriever(docs, embedding_model=embedder).search("göl", k=50)) == len(docs)


def test_vector_embeds_corpus_once(docs: list[str], embedder: TrigramEmbedder) -> None:
    r = VectorRetriever(docs, embedding_model=embedder)
    r.search("a")
    r.search("b")
    assert embedder.document_calls == 1
    assert embedder.query_calls == 2


def test_vector_search_many_matches_search(docs: list[str], embedder: TrigramEmbedder) -> None:
    r = VectorRetriever(docs, embedding_model=embedder)
    queries = ["en uzun nehir", "başkent", "kitap"]
    batched = r.search_many(queries, k=2)
    assert [[x.index for x in res] for res in batched] == [
        [x.index for x in r.search(q, k=2)] for q in queries
    ]


def test_vector_search_many_uses_batch_api(docs: list[str], embedder: TrigramEmbedder) -> None:
    class Batched(TrigramEmbedder):
        batch_calls = 0

        def embed_queries(self, texts: list[str]) -> np.ndarray:
            self.batch_calls += 1
            return np.stack([self._vec(t) for t in texts])

    batched = Batched()
    r = VectorRetriever(docs, embedding_model=batched)
    out = r.search_many(["nehir", "göl"], k=1)
    assert batched.batch_calls == 1
    assert batched.query_calls == 0
    assert [o[0].index for o in out] == [0, 2]


def test_vector_rejects_bad_embedder_shape(docs: list[str]) -> None:
    class Bad(TrigramEmbedder):
        def embed_documents(self, texts: list[str]) -> np.ndarray:  # type: ignore[override]
            return np.zeros((1, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="shape"):
        VectorRetriever(docs, embedding_model=Bad())


def test_zero_vector_does_not_crash(embedder: TrigramEmbedder) -> None:
    r = VectorRetriever(["...", "elma"], embedding_model=embedder)
    assert len(r.search("!!!", k=2)) == 2


# ------------------------------------------------------------------ RRF


def test_rrf_basic() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1]], k=60)
    assert [doc for doc, _ in fused] == [1, 3, 2]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_weights() -> None:
    fused = reciprocal_rank_fusion([[1, 2], [2, 1]], k=0, weights=[1.0, 3.0])
    assert fused[0][0] == 2


def test_rrf_validation() -> None:
    with pytest.raises(ValueError, match="weights"):
        reciprocal_rank_fusion([[1]], weights=[1.0, 2.0])
    with pytest.raises(ValueError, match="k must"):
        reciprocal_rank_fusion([[1]], k=-1)


def test_rrf_empty() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


# ------------------------------------------------------------------ weighted fusion


class FixedScores:
    """Minimal retriever double with known per-document scores."""

    def __init__(self, texts: list[str], scores: dict[int, float]) -> None:
        self.texts = texts
        self.metadatas: list[dict[str, object]] = [{} for _ in texts]
        self.scores = scores

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        results = [
            SearchResult(text=self.texts[i], score=score, index=i, metadata={})
            for i, score in sorted(self.scores.items())
        ]
        return results[:k]


def test_weighted_score_fusion_normalizes_before_summing() -> None:
    texts = ["a", "b", "c"]
    first = FixedScores(texts, {0: 10.0, 1: 0.0, 2: 5.0})
    second = FixedScores(texts, {0: 1.0, 1: 2.0, 2: 3.0})
    hybrid = HybridRetriever([first, second], weights=[1.0, 1.5], fusion="weighted")
    results = hybrid.search("anything", k=3)
    assert [r.index for r in results] == [2, 0, 1]
    assert [r.score for r in results] == pytest.approx([2.0, 1.0, 0.75])


def test_weighted_score_fusion_helper_validation() -> None:
    with pytest.raises(ValueError, match="weights"):
        weighted_score_fusion([[(0, 1.0)]], weights=[1.0, 2.0])
    assert weighted_score_fusion([]) == []


def test_weighted_score_fusion_equal_scores_contribute_full_weight() -> None:
    assert weighted_score_fusion([[(0, 4.0), (1, 4.0)]], weights=[1.5]) == [
        (0, 1.5),
        (1, 1.5),
    ]
    assert weighted_score_fusion([[(2, 7.0)]], weights=[2.0]) == [(2, 2.0)]


def test_hybrid_repr_shows_fusion_mode() -> None:
    texts = ["a", "b"]
    first = FixedScores(texts, {0: 1.0, 1: 0.0})
    second = FixedScores(texts, {0: 0.0, 1: 1.0})
    hybrid = HybridRetriever([first, second], fusion="weighted")
    assert "fusion='weighted'" in repr(hybrid)


# ------------------------------------------------------------------ HybridRetriever


def test_hybrid_target_api(docs: list[str], embedder: TrigramEmbedder) -> None:
    metin = " ".join(docs)
    chunks = SentenceChunker(max_chars=800, overlap_sentences=1).split(metin)
    retriever = HybridRetriever.from_texts(chunks, embedding_model=embedder, stemmer="snowball")
    sonuclar = retriever.search("Türkiye'nin en uzun nehri hangisidir?", k=5)
    assert sonuclar[0].text.startswith("Kızılırmak")


def test_hybrid_combines_both_sides(docs: list[str], embedder: TrigramEmbedder) -> None:
    hybrid = HybridRetriever.from_texts(docs, embedding_model=embedder)
    bm25, vector = hybrid.retrievers
    assert isinstance(bm25, BM25Retriever)
    assert isinstance(vector, VectorRetriever)
    # BM25 finds nothing for an unknown word but the vector side still returns results.
    assert bm25.search("qqq", k=3) == []
    assert len(hybrid.search("qqq", k=3)) == 3


def test_hybrid_scores_are_rrf(docs: list[str], embedder: TrigramEmbedder) -> None:
    hybrid = HybridRetriever.from_texts(docs, embedding_model=embedder, rrf_k=60)
    top = hybrid.search("Kızılırmak nehri", k=1)[0]
    assert top.index == 0
    assert top.score == pytest.approx(2 / 61)  # first in both rankings


def test_hybrid_search_many(docs: list[str], embedder: TrigramEmbedder) -> None:
    hybrid = HybridRetriever.from_texts(docs, embedding_model=embedder)
    queries = ["nehir", "başkent Ankara", "kitap"]
    assert [[r.index for r in res] for res in hybrid.search_many(queries, k=3)] == [
        [r.index for r in hybrid.search(q, k=3)] for q in queries
    ]


def test_hybrid_metadata(docs: list[str], embedder: TrigramEmbedder) -> None:
    metas = [{"id": i} for i in range(len(docs))]
    hybrid = HybridRetriever.from_texts(docs, embedding_model=embedder, metadatas=metas)
    hit = hybrid.search("Van Gölü", k=1)[0]
    assert hit.metadata == {"id": 2}


def test_hybrid_validation(docs: list[str], embedder: TrigramEmbedder) -> None:
    with pytest.raises(ValueError, match="at least one"):
        HybridRetriever([])
    with pytest.raises(ValueError, match="same texts"):
        HybridRetriever([BM25Retriever(docs), BM25Retriever(docs[:2])])
    with pytest.raises(ValueError, match="weights"):
        HybridRetriever([BM25Retriever(docs)], weights=[1.0, 2.0])


def test_hybrid_of_two_bm25(docs: list[str]) -> None:
    hybrid = HybridRetriever([BM25Retriever(docs), BM25Retriever(docs, stemmer="prefix")])
    assert hybrid.search("kitaplar", k=1)[0].index == 3


def test_registry_has_all_retrievers() -> None:
    assert {"bm25", "vector", "hybrid"} <= set(retrievers.names())


# ------------------------------------------------------------------ real model (slow)


@pytest.mark.slow
def test_real_sentence_transformer(docs: list[str]) -> None:
    pytest.importorskip("sentence_transformers")
    r = HybridRetriever.from_texts(docs, embedding_model="intfloat/multilingual-e5-small")
    vector = r.retrievers[1]
    assert isinstance(vector, VectorRetriever)
    assert vector.embedder.query_prefix == "query: "  # type: ignore[attr-defined]
    assert r.search("Türkiye'nin en yüksek dağı hangisidir?", k=1)[0].index == 4
    assert vector.search("Türkiye'nin başkenti neresidir?", k=1)[0].index == 1
