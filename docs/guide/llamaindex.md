# LlamaIndex Rehberi

!!! abstract "English"
    This page shows how to split Turkish documents with `TurkishNodeParser` and index the resulting nodes in a LlamaIndex `VectorStoreIndex`. The `llamaindex` extra installs `llama-index-core` only; the real E5 example also uses `llama-index-embeddings-huggingface`. `MockEmbedding` is available through `--mock` for offline smoke tests.

`TurkRAGRetriever` is a LangChain adapter. For LlamaIndex, use `TurkishNodeParser`; it wraps any TürkRAG chunker and keeps Turkish sentence boundaries intact.

## Kurulum

`TurkishNodeParser` yalnızca `llama-index-core` ister. Gerçek E5 örneği için HuggingFace embedding paketini ayrıca kurun:

```bash
uv sync --extra llamaindex
uv pip install llama-index-embeddings-huggingface
```

`--mock` modu yalnızca `llama-index-core` ile çalışır ve model indirmez.

## Cümle sınırlarını koruyarak node üretme

```python
from llama_index.core import Document
from turkrag.chunking import SentenceChunker
from turkrag.integrations.llamaindex import TurkishNodeParser

parser = TurkishNodeParser.from_defaults(chunker=SentenceChunker(max_chars=60, overlap_sentences=1))

doc = Document(
    text=("T.C. Sağlık Bakanlığı raporu geldi. Dr. Ayşe inceledi. Toplantı bitti."),
    metadata={"kaynak": "rapor", "yil": 2024},
)

for node in parser.get_nodes_from_documents([doc]):
    print(repr(node.get_content()))
```

Beklenen çıktı:

```text
'T.C. Sağlık Bakanlığı raporu geldi. Dr. Ayşe inceledi.'
'Dr. Ayşe inceledi. Toplantı bitti.'
```

`Dr.` ve `T.C.` gibi kısaltmalar cümle sonu sanılmaz. `overlap_sentences=1` ikinci node'un başına önceki node'un son cümlesini ekler.

## VectorStoreIndex ile kullanma

Embedding tarafında `HuggingFaceEmbedding` ile yerel bir E5 modeli kullanın. E5 modellerinde sorgu ve belge önekleri kaliteyi doğrudan etkiler; `query_instruction="query: "` ve `text_instruction="passage: "` değerlerini açıkça verin.

```python
from llama_index.core import Document, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from turkrag.integrations.llamaindex import TurkishNodeParser

parser = TurkishNodeParser.from_defaults(max_chars=800, overlap_sentences=1)
embed_model = HuggingFaceEmbedding(
    model_name="intfloat/multilingual-e5-small",
    query_instruction="query: ",
    text_instruction="passage: ",
)

docs = [
    Document(
        text="Türkiye'nin en uzun nehri Kızılırmak'tır. Kızılırmak Karadeniz'e dökülür.",
        metadata={"konu": "coğrafya"},
    ),
    Document(
        text="Ankara, 1923'ten beri Türkiye'nin başkentidir. T.C. Anayasa'sında bu durum yer alır.",
        metadata={"konu": "tarih"},
    ),
]

index = VectorStoreIndex.from_documents(
    docs,
    transformations=[parser],
    embed_model=embed_model,
)
results = index.as_retriever(similarity_top_k=1).retrieve("Başkent neresidir?")
for result in results:
    print(result.node.get_content())
```

İlk çalıştırmada model indirilir. Sorgu yanıtı üretmek için ayrıca bir LLM gerekir; bu örnek yalnızca yerel embedding ve retrieval kullanır. Gerçek bir uygulamada `as_query_engine()` ile bir LLM bağlayabilirsiniz.

`MockEmbedding` her metne aynı sabit vektörü verir; sıralama anlamsızdır. Yalnızca ağ erişimi olmadan duman testi için `--mock` kullanın.

## Çalıştırılabilir örnek

Depodaki `examples/llamaindex_quickstart.py` dosyası yukarıdaki akışı çalıştırır. Varsayılan mod gerçek E5 modelini indirir ve HuggingFace embedding paketini ister:

```bash
uv run --extra llamaindex --with llama-index-embeddings-huggingface python examples/llamaindex_quickstart.py
```

Ağ erişimi olmadan sadece import ve index kurulumunu denetlemek için:

```bash
uv run --extra llamaindex python examples/llamaindex_quickstart.py --mock
```
