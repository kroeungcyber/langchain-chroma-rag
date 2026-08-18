# lcrag/query.py
from __future__ import annotations

from typing import Iterator

from langchain_core.documents import Document

from . import pipeline


def query(question: str) -> Iterator[str]:
    """Stream the answer token by token (like the Ollama chat stream).

    Sources are not part of the stream; call `sources(question)` after the
    stream finishes to print them.
    """
    embeddings = pipeline.build_embeddings()
    store = pipeline.load_chroma(embeddings)
    retriever = pipeline.build_hybrid_retriever(store, pipeline.store_documents(store))
    chain = pipeline.build_answer_chain(retriever, pipeline.build_chat_model())
    for token in chain.stream(question):
        yield token


def sources(question: str) -> list[Document]:
    embeddings = pipeline.build_embeddings()
    store = pipeline.load_chroma(embeddings)
    retriever = pipeline.build_hybrid_retriever(store, pipeline.store_documents(store))
    return list(retriever.invoke(question))


def status() -> dict:
    embeddings = pipeline.build_embeddings()
    store = pipeline.load_chroma(embeddings)
    ids = store.get()["ids"]
    return {"collection": store._collection.name, "chunks": len(ids)}  # noqa: SLF001
