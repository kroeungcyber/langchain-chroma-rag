# lcrag/pipeline.py
"""The LangChain + Chroma RAG pipeline: split -> embed -> store -> hybrid
retrieve -> LCEL answer chain.

Everything is parameterized by constructor args so tests can swap in
FakeEmbeddings and FakeListChatModel and run fully offline.
"""
from __future__ import annotations

import os
from pathlib import Path

from langchain_classic.retrievers import EnsembleRetriever
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config


def get_env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def split_documents(
    docs: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    size = chunk_size if chunk_size is not None else int(get_env("LCRAG_CHUNK_SIZE", str(config.CHUNK_SIZE_DEFAULT)))
    overlap = (
        chunk_overlap
        if chunk_overlap is not None
        else int(get_env("LCRAG_CHUNK_OVERLAP", str(config.CHUNK_OVERLAP_DEFAULT)))
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    return splitter.split_documents(docs)


def build_embeddings(model: str | None = None) -> Embeddings:
    name = model or get_env("LCRAG_EMBED_MODEL", config.EMBED_MODEL_DEFAULT)
    return OllamaEmbeddings(model=name, base_url=get_env("LCRAG_OLLAMA_HOST", config.OLLAMA_HOST_DEFAULT))


def build_chroma(
    docs: list[Document],
    embeddings: Embeddings,
    persist_dir: str | Path | None = None,
    collection: str | None = None,
) -> Chroma:
    directory = persist_dir or get_env("LCRAG_CHROMA_DIR", str(config.CHROMA_DIR_DEFAULT))
    name = collection or get_env("LCRAG_COLLECTION", config.COLLECTION_DEFAULT)
    return Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=str(directory),
        collection_name=name,
    )


def load_chroma(
    embeddings: Embeddings,
    persist_dir: str | Path | None = None,
    collection: str | None = None,
) -> Chroma:
    directory = persist_dir or get_env("LCRAG_CHROMA_DIR", str(config.CHROMA_DIR_DEFAULT))
    name = collection or get_env("LCRAG_COLLECTION", config.COLLECTION_DEFAULT)
    return Chroma(
        embedding_function=embeddings,
        persist_directory=str(directory),
        collection_name=name,
    )


def store_documents(store: Chroma) -> list[Document]:
    """Reconstruct the stored documents from Chroma (single source of truth
    used by the BM25 half of the hybrid retriever)."""
    data = store.get(include=["documents", "metadatas"])
    docs: list[Document] = []
    for text, meta in zip(data["documents"], data["metadatas"]):
        docs.append(Document(page_content=text, metadata=dict(meta)))
    return docs


def build_hybrid_retriever(store: Chroma, docs: list[Document], top_k: int | None = None) -> EnsembleRetriever:
    k = top_k if top_k is not None else int(get_env("LCRAG_TOP_K", str(config.TOP_K_DEFAULT)))
    chroma_retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": k})
    bm25 = BM25Retriever.from_documents(docs)
    bm25.k = k
    return EnsembleRetriever(retrievers=[chroma_retriever, bm25], weights=[0.7, 0.3])


def build_chat_model(model: str | None = None) -> BaseChatModel:
    name = model or get_env("LCRAG_CHAT_MODEL", config.CHAT_MODEL_DEFAULT)
    return ChatOllama(model=name, base_url=get_env("LCRAG_OLLAMA_HOST", config.OLLAMA_HOST_DEFAULT))


def format_docs(docs: list[Document]) -> str:
    parts = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "")
        where = f"{source}" + (f" p.{page}" if page != "" else "")
        parts.append(f"[{i}] {doc.page_content}\n(from {where})")
    return "\n\n".join(parts)


def build_answer_chain(retriever: Runnable, chat_model: BaseChatModel) -> Runnable:
    prompt = ChatPromptTemplate.from_template(config.PROMPT_TEMPLATE)
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | chat_model
        | StrOutputParser()
    )
