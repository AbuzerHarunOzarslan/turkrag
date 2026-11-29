import pytest

pytest.importorskip("llama_index.core")

from llama_index.core import Document

from turkrag.chunking import ParagraphChunker
from turkrag.integrations.llamaindex import TurkishNodeParser

TEXT = "Prof. Dr. Ayşe geldi. Ders başladı.\n\nII. Mahmut dönemi anlatıldı. Herkes dinledi."


def test_node_parser_splits_turkish_text() -> None:
    parser = TurkishNodeParser.from_defaults(max_chars=40)
    nodes = parser.get_nodes_from_documents([Document(text=TEXT, metadata={"src": "a"})])
    contents = [n.get_content() for n in nodes]
    assert contents[0] == "Prof. Dr. Ayşe geldi. Ders başladı."
    assert all(not c.endswith(("Dr.", "Prof.", "II.")) for c in contents)
    assert all(n.metadata["src"] == "a" for n in nodes)


def test_node_parser_custom_chunker() -> None:
    parser = TurkishNodeParser.from_defaults(chunker=ParagraphChunker(max_chars=1000))
    assert parser.split_text(TEXT) == [TEXT]


def test_class_name() -> None:
    assert TurkishNodeParser.class_name() == "TurkishNodeParser"
