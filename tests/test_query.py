from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

from lcrag import pipeline, query as query_mod


def test_status_reports_collection_and_chunk_count(tmp_path, monkeypatch):
    embeddings = FakeEmbeddings(size=64)
    docs = [Document(page_content="alpha", metadata={"source": "a.pdf"})]
    pipeline.build_chroma(docs, embeddings, persist_dir=tmp_path / "chroma", collection="test-c")

    monkeypatch.setenv("LCRAG_CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("LCRAG_COLLECTION", "test-c")
    monkeypatch.setattr(pipeline, "build_embeddings", lambda: embeddings)

    info = query_mod.status()
    assert info == {"collection": "test-c", "chunks": 1}


def test_sources_returns_documents(tmp_path, monkeypatch):
    embeddings = FakeEmbeddings(size=64)
    docs = [
        Document(page_content="hazardous work minimum age is 18", metadata={"source": "x.pdf", "page": 3}),
        Document(page_content="unrelated forestry text", metadata={"source": "y.pdf", "page": 0}),
    ]
    pipeline.build_chroma(docs, embeddings, persist_dir=tmp_path / "chroma")

    monkeypatch.setenv("LCRAG_CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(pipeline, "build_embeddings", lambda: embeddings)

    hits = query_mod.sources("hazardous work age")
    assert hits
    assert any("x.pdf" in hit.metadata["source"] for hit in hits)
