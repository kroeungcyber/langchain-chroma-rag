# lcrag/ingest.py
from __future__ import annotations

from pathlib import Path

from . import pipeline
from .loader import load_directory


def ingest(path: str | Path, persist_dir: str | Path | None = None, collection: str | None = None) -> int:
    """Load PDFs, split, embed, and store them in the persistent Chroma
    collection. Returns the number of chunks stored."""
    docs = load_directory(path)
    chunks = pipeline.split_documents(docs)
    pipeline.build_chroma(chunks, pipeline.build_embeddings(), persist_dir=persist_dir, collection=collection)
    return len(chunks)
