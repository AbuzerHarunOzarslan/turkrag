import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("langchain_text_splitters")

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from turkrag.chunking import WindowChunker
from turkrag.integrations.langchain import TurkishTextSplitter, TurkRAGRetriever
from turkrag.retrieval import BM25Retriever

TEXT = "T.C. Sağlık Bakanlığı'ndan Dr. Ayşe geldi. Toplantı başladı. Bütçe vb. konular konuşuldu."


def test_splitter_respects_turkish_sentences() -> None:
    pieces = TurkishTextSplitter(max_chars=45).split_text(TEXT)
    assert pieces == [
        "T.C. Sağlık Bakanlığı'ndan Dr. Ayşe geldi.",
        "Toplantı başladı.",
        "Bütçe vb. konular konuşuldu.",
    ]


def test_splitter_with_custom_chunker() -> None:
    splitter = TurkishTextSplitter(chunker=WindowChunker(window_sentences=2, overlap_sentences=1))
    assert len(splitter.split_text(TEXT)) == 2


def test_split_documents_keeps_metadata_and_start_index() -> None:
    splitter = TurkishTextSplitter(max_chars=45, add_start_index=True)
    docs = splitter.split_documents([Document(page_content=TEXT, metadata={"source": "x"})])
    assert len(docs) == 3
    assert all(d.metadata["source"] == "x" for d in docs)
    assert docs[1].metadata["start_index"] == TEXT.index("Toplantı")


def test_retriever_wrapper() -> None:
    docs = [
        Document(page_content="Kitaplarımızdan biri kayboldu.", metadata={"id": 1}),
        Document(page_content="Hava bugün çok güzel.", metadata={"id": 2}),
    ]
    retriever = TurkRAGRetriever.from_documents(docs, kind="bm25", k=1)
    assert isinstance(retriever, BaseRetriever)
    found = retriever.invoke("kitap")
    assert len(found) == 1
    assert found[0].metadata["id"] == 1
    assert found[0].metadata["score"] > 0


def test_retriever_wraps_existing_instance() -> None:
    wrapped = TurkRAGRetriever(retriever=BM25Retriever(["elma", "armut"]), k=2)
    assert [d.page_content for d in wrapped.invoke("armut")] == ["armut"]
