# LangChain ve LlamaIndex Entegrasyonları

!!! abstract "English"
    This page shows how to use TürkRAG's Turkish-aware text splitter and retrievers inside LangChain and LlamaIndex pipelines, including `TurkishTextSplitter`, `TurkRAGRetriever`, and `TurkishNodeParser`.

## LangChain Entegrasyonu

### TurkishTextSplitter

`TurkishTextSplitter`, LangChain'in `TextSplitter` arayüzünü uygulayan ve TürkRAG chunker'larından herhangi birini saran bir sınıftır. Varsayılan olarak `SentenceChunker` kullanır. `create_documents`, `split_documents` ve `add_start_index=True` gibi standart LangChain özellikleri çalışır; başlangıç ofseti TürkRAG'ın tam ofsetlerinden gelir.

```python
from turkrag.integrations.langchain import TurkishTextSplitter
from turkrag.chunking import SentenceChunker

# Varsayılan ayarlarla (max_chars=800, overlap_sentences=0)
splitter = TurkishTextSplitter()

metin = (
    "T.C. Başbakanlık Devlet Arşivleri Genel Müdürlüğü'nün 2023 yılı faaliyet raporuna göre, "
    "Prof. Dr. Ahmet Yılmaz'ın yönetiminde hazırlanan belgeler, Osmanlı döneminden günümüze "
    "kadar uzanan değerli arşiv materyallerini içermektedir. Dr. Ayşe Demir'in katkılarıyla "
    "dijitalleştirme projeleri hız kazanmıştır."
)

parcalar = splitter.split_text(metin)
print(f"Parça sayısı: {len(parcalar)}")
for i, parca in enumerate(parcalar):
    print(f"--- Parça {i + 1} ({len(parca)} karakter) ---")
    print(parca[:200] + ("..." if len(parca) > 200 else ""))
```

**Özel chunker ile kullanım:**

```python
from turkrag.chunking import SentenceChunker
from turkrag.integrations.langchain import TurkishTextSplitter

# overlap_sentences=1 ile ardışık parçalarda 1 cümle örtüşme
chunker = SentenceChunker(max_chars=500, overlap_sentences=1)
splitter = TurkishTextSplitter(chunker=chunker)

parcalar = splitter.split_text(metin)
print(f"Parça sayısı (overlap=1): {len(parcalar)}")
```

**LangChain Document nesneleriyle kullanım:**

```python
from langchain_core.documents import Document
from turkrag.integrations.langchain import TurkishTextSplitter

docs = [Document(page_content=metin, metadata={"kaynak": "devlet_arsivleri", "yil": 2023})]

splitter = TurkishTextSplitter(max_chars=400, overlap_sentences=1)
parca_docs = splitter.split_documents(docs)

print(f"Oluşan Document sayısı: {len(parca_docs)}")
for doc in parca_docs:
    print(f"Metadata: {doc.metadata}")
    print(f"İçerik (ilk 150 chr): {doc.page_content[:150]}...")
    print()
```

### TurkRAGRetriever

`TurkRAGRetriever`, herhangi bir TürkRAG retriever'ını (BM25, Vector, Hybrid) LangChain'in `BaseRetriever` arayüzüne uygun hale getirir. Skorlar metadata içinde döner.

#### Belgelerden doğrudan retriever oluşturma (`from_documents`)

```python
from turkrag.integrations.langchain import TurkRAGRetriever
from langchain_core.documents import Document

docs = [
    Document(
        page_content="Türkiye'nin en uzun nehri Kızılırmak'tır. Kızılırmak, Sivas ilinde doğar ve Kızılırmak deltası ile Karadeniz'e dökülür.",
        metadata={"konu": "coğrafya", "nehir": "Kızılırmak"},
    ),
    Document(
        page_content="Prof. Dr. Ali Bey, 1. Dünya Savaşı'nı anlattı. Çok ilginçti! T.C. tarih kurulu toplantısında konuştu.",
        metadata={"konu": "tarih", "yazar": "Prof. Dr. Ali Bey"},
    ),
    Document(
        page_content="Dr. Ayşe Demir'in çalışmaları, Osmanlı arşiv belgelerinin dijitalleştirilmesi üzerine odaklanmaktadır.",
        metadata={"konu": "arşiv", "yazar": "Dr. Ayşe Demir"},
    ),
]

# BM25 retriever oluştur
bm25_retriever = TurkRAGRetriever.from_documents(docs, kind="bm25", k=3)

# Vector retriever oluştur (embedding_model verilmezse intfloat/multilingual-e5-small kullanılır)
vector_retriever = TurkRAGRetriever.from_documents(
    docs, kind="vector", k=3, embedding_model="intfloat/multilingual-e5-small"
)

# Hybrid retriever oluştur
hybrid_retriever = TurkRAGRetriever.from_documents(
    docs, kind="hybrid", k=3, embedding_model="intfloat/multilingual-e5-small"
)

# Sorgu çalıştır
query = "Türkiye'nin en uzun nehri hangisidir?"
results = hybrid_retriever.invoke(query)

print(f"Sorgu: {query}")
for i, doc in enumerate(results):
    score = doc.metadata.get("score", "N/A")
    print(f"Sonuç {i + 1} (skor: {score:.4f}): {doc.page_content[:100]}...")
    print(f"  Metadata: {doc.metadata}")
```

#### Mevcut retriever'ı sarmalama

```python
from turkrag.retrieval import BM25Retriever
from turkrag.integrations.langchain import TurkRAGRetriever

# TürkRAG BM25Retriever oluştur
chunks = [
    "T.C. Başbakanlık arşivlerinde Osmanlıca belgeler bulunmaktadır.",
    "Prof. Dr. Ahmet Yılmaz bu belgeleri incelemiştir.",
    "Dr. Ayşe Demir dijitalleştirme projesini yönetmektedir.",
]
bm25 = BM25Retriever(chunks, stemmer="snowball")

# LangChain retriever olarak sarmala
lc_retriever = TurkRAGRetriever(retriever=bm25, k=2)

results = lc_retriever.invoke("Osmanlıca belgeleri kim incelemiş?")
for doc in results:
    print(f"Skor: {doc.metadata.get('score'):.4f} | İçerik: {doc.page_content}")
```

#### LCEL zinciri içinde kullanım

```python
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from turkrag.integrations.langchain import TurkRAGRetriever
from langchain_core.documents import Document


# Bulunan belgeleri prompt'a yerleştirecek bir biçimlendirici
def format_docs(docs):
    return "\n\n".join([f"[Skor: {d.metadata.get('score', 0):.3f}] {d.page_content}" for d in docs])


docs = [
    Document(
        page_content="Kızılırmak Türkiye'nin en uzun nehridir.", metadata={"kaynak": "coğrafya"}
    ),
    Document(
        page_content="Yeşilırmak Samsun'da Karadeniz'e dökülür.", metadata={"kaynak": "coğrafya"}
    ),
    Document(page_content="Sakarya Nehri, Ankara'da doğar.", metadata={"kaynak": "coğrafya"}),
]

retriever = TurkRAGRetriever.from_documents(docs, kind="bm25", k=2)

# Retrieval zinciri
retrieval_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | ChatPromptTemplate.from_template("Soru: {question}\n\nBağlam:\n{context}\n\nCevap:")
    # Burada normalde bir LLM gelirdi, örnek için sadece prompt'u yazdırıyoruz
)

# Test
result = retrieval_chain.invoke("Türkiye'nin en uzun nehri?")
print(result.to_string() if hasattr(result, "to_string") else result)
```

---

## LlamaIndex Entegrasyonu

### TurkishNodeParser

`TurkishNodeParser`, LlamaIndex'in `NodeParser` arayüzünü uygulayan ve TürkRAG chunker'larını kullanarak metinleri cümle sınırlarına göre parçalayan bir sınıftır.

```python
from turkrag.integrations.llamaindex import TurkishNodeParser
from turkrag.chunking import SentenceChunker
from llama_index.core import Document as LlamaDocument

# Varsayılan ayarlarla (SentenceChunker, max_chars=800)
parser = TurkishNodeParser.from_defaults()

metin = (
    "T.C. Cumhurbaşkanlığı Devlet Arşivleri Başkanlığı'na bağlı olarak, "
    "Prof. Dr. Mustafa Kemal Atatürk'ün yazdığı mektuplar dijital ortama taşınmıştır. "
    "Dr. Ayşe Kaya'nın koordinasyonundaki ekip, 10.000'den fazla belgeyi işlemiştir. "
    "Bu çalışma, tarih araştırmacıları için büyük bir kaynak olacaktır."
)

doc = LlamaDocument(text=metin, metadata={"kaynak": "devlet_arsivleri", "yil": 2024})

nodes = parser.get_nodes_from_documents([doc])

print(f"Node sayısı: {len(nodes)}")
for i, node in enumerate(nodes):
    print(f"\n--- Node {i + 1} ---")
    print(f"Metin (ilk 200 chr): {node.text[:200]}...")
    print(f"Metadata: {node.metadata}")
```

**Özel chunker ile kullanım:**

```python
from turkrag.chunking import SentenceChunker
from turkrag.integrations.llamaindex import TurkishNodeParser
from llama_index.core import Document as LlamaDocument

# Daha küçük parçalar, 1 cümle örtüşme ile
chunker = SentenceChunker(max_chars=300, overlap_sentences=1)
parser = TurkishNodeParser.from_defaults(chunker=chunker)

nodes = parser.get_nodes_from_documents([doc])
print(f"Node sayısı (max_chars=300, overlap=1): {len(nodes)}")
for node in nodes:
    print(f"- {len(node.text)} chr: {node.text[:100]}...")
```

**LlamaIndex Pipeline (IngestionPipeline) içinde kullanım:**

```python
from llama_index.core.ingestion import IngestionPipeline
from turkrag.integrations.llamaindex import TurkishNodeParser
from llama_index.core import Document as LlamaDocument
from turkrag.chunking import SentenceChunker
# from llama_index.embeddings.huggingface import HuggingFaceEmbedding  # Gerçek kullanımda

# TürkRAG parser ile ingestion pipeline
parser = TurkishNodeParser.from_defaults(
    chunker=SentenceChunker(max_chars=500, overlap_sentences=1)
)

pipeline = IngestionPipeline(
    transformations=[
        parser,
        # HuggingFaceEmbedding(model_name="intfloat/multilingual-e5-small"),  # Gerçek embedding
    ]
)

docs = [
    LlamaDocument(
        text="Türkiye'nin başkenti Ankara'dır. T.C. Anayasa'sına göre Ankara, 13 Ekim 1923'te başkent ilan edilmiştir.",
        metadata={"konu": "tarih", "kategori": "resmi"},
    ),
    LlamaDocument(
        text="Prof. Dr. Ali Bey'in 1. Dünya Savaşı üzerine yazdığı kitap, T.C. Tarih Kurulu'nda tartışıldı.",
        metadata={"konu": "tarih", "yazar": "Prof. Dr. Ali Bey"},
    ),
]

nodes = pipeline.run(documents=docs)
print(f"Oluşan node sayısı: {len(nodes)}")
for node in nodes:
    print(f"- {node.text[:120]}... (metadata: {node.metadata})")
```

---

## Karşılaştırma ve Seçim Kılavuzu

| Özellik | `TurkishTextSplitter` (LangChain) | `TurkishNodeParser` (LlamaIndex) |
|---------|-----------------------------------|----------------------------------|
| **Arayüz** | LangChain `TextSplitter` | LlamaIndex `NodeParser` |
| **Çıktı** | `List[str]` veya `List[Document]` | `List[BaseNode]` |
| **Overlap desteği** | Evet (`overlap_sentences`) | Evet (`overlap_sentences`) |
| **Metadata korunumu** | `split_documents` ile evet | `get_nodes_from_documents` ile evet |
| **Özel chunker** | `chunker` parametresi | `chunker` parametresi |

Her iki entegrasyon da TürkRAG'ın **Türkçe cümle sınırlarını tanıyan** parçalama yeteneğini (kısaltmalar: Dr., Prof., T.C., vb. ile bölünmemesi) ilgili framework'ün yerel arayüzüne getirir.

Ayrıntılı rehber: [LlamaIndex](llamaindex.md).
