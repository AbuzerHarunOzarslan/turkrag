"""Run a Turkish-aware LlamaIndex pipeline.

The ``llamaindex`` extra installs ``llama-index-core`` only. The default path
also needs ``llama-index-embeddings-huggingface`` and downloads
``intfloat/multilingual-e5-small``. Pass ``--mock`` for a deterministic offline
smoke test using only the core extra; ``MockEmbedding`` returns constant vectors,
so retrieval ranking is not meaningful in that mode.
"""

from __future__ import annotations

import argparse

from llama_index.core import Document, VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding

from turkrag.integrations.llamaindex import TurkishNodeParser

MODEL_NAME = "intfloat/multilingual-e5-small"


def build_embed_model(mock: bool):
    if mock:
        return MockEmbedding(embed_dim=8)
    # Optional extra: the adapter extra deliberately ships core only.
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding  # noqa: PLC0415

    return HuggingFaceEmbedding(
        model_name=MODEL_NAME,
        query_instruction="query: ",
        text_instruction="passage: ",
    )


def main(argv: list[str] | None = None) -> None:
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument(
        "--mock",
        action="store_true",
        help="use constant offline embeddings; retrieval ranking is meaningless",
    )
    args = arguments.parse_args(argv)

    parser = TurkishNodeParser.from_defaults(max_chars=60, overlap_sentences=1)
    documents = [
        Document(
            text=("T.C. Sağlık Bakanlığı raporu geldi. Dr. Ayşe inceledi. Toplantı bitti."),
            metadata={"kaynak": "rapor", "yil": 2024},
        ),
        Document(
            text=(
                "Türkiye'nin en uzun nehri Kızılırmak'tır. "
                "Kızılırmak Sivas'ta doğar ve Karadeniz'e dökülür."
            ),
            metadata={"konu": "coğrafya"},
        ),
    ]

    nodes = parser.get_nodes_from_documents(documents)
    print(f"{len(nodes)} node produced by TurkishNodeParser")
    for index, node in enumerate(nodes, start=1):
        print(f"node {index}: {node.get_content()}")

    embed_model = build_embed_model(args.mock)
    index = VectorStoreIndex.from_documents(
        documents,
        transformations=[parser],
        embed_model=embed_model,
    )
    if args.mock:
        print("mock mode: constant embeddings; retrieval ranking is not meaningful")
        print(f"indexed {len(index.docstore.docs)} nodes")
        return

    results = index.as_retriever(similarity_top_k=1).retrieve(
        "Türkiye'nin en uzun nehri hangisidir?"
    )
    print(f"top hit: {results[0].node.get_content()}")


if __name__ == "__main__":
    main()
