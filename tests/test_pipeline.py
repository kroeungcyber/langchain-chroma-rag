from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from lcrag import pipeline

DOCS = [
    Document(
        page_content="The minimum age for hazardous work is 18 years.",
        metadata={"source": "a.pdf", "page": 1},
    ),
    Document(
        page_content="The convention sets a minimum age of 15 for ordinary work.",
        metadata={"source": "a.pdf", "page": 2},
    ),
    Document(
        page_content="Forestry financing requires public investment in rural areas.",
        metadata={"source": "b.pdf", "page": 0},
    ),
]


def test_split_documents_respects_chunk_size():
    long_doc = Document(page_content="word " * 400, metadata={"source": "c.pdf"})
    chunks = pipeline.split_documents([long_doc], chunk_size=100, chunk_overlap=10)
    assert len(chunks) > 1
    assert all(chunk.metadata.get("source") == "c.pdf" for chunk in chunks)


def test_chroma_roundtrip_with_fake_embeddings(tmp_path):
    embeddings = FakeEmbeddings(size=64)
    store = pipeline.build_chroma(DOCS, embeddings, persist_dir=tmp_path / "chroma")
    assert store._collection.count() == 3  # noqa: SLF001

    loaded = pipeline.load_chroma(embeddings, persist_dir=tmp_path / "chroma")
    restored = pipeline.store_documents(loaded)
    assert len(restored) == 3
    assert all("source" in doc.metadata for doc in restored)


def test_hybrid_retriever_returns_relevant_docs(tmp_path):
    embeddings = FakeEmbeddings(size=64)
    store = pipeline.build_chroma(DOCS, embeddings, persist_dir=tmp_path / "chroma")
    retriever = pipeline.build_hybrid_retriever(store, DOCS, top_k=2)
    hits = retriever.invoke("minimum age for hazardous work")
    assert hits, "hybrid retriever returned no documents"
    assert any("hazardous" in hit.page_content for hit in hits)


def test_answer_chain_with_fake_chat_model(tmp_path):
    embeddings = FakeEmbeddings(size=64)
    store = pipeline.build_chroma(DOCS, embeddings, persist_dir=tmp_path / "chroma")
    retriever = pipeline.build_hybrid_retriever(store, DOCS, top_k=2)
    chat = FakeListChatModel(responses=["The minimum age is 18."])
    chain = pipeline.build_answer_chain(retriever, chat)
    assert chain.invoke("minimum age?") == "The minimum age is 18."


def test_format_docs_includes_source_and_page():
    rendered = pipeline.format_docs(DOCS[:1])
    assert "a.pdf" in rendered
    assert "p.1" in rendered
    assert "hazardous work" in rendered
