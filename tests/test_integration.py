"""Real-model integration test: real Ollama embeddings + chat against the
sample corpus. Skips when Ollama or the models are absent (same pattern as
secure-rag's suite), so `pytest` stays green with zero external services.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from lcrag import ingest as ingest_mod
from lcrag import pipeline, query as query_mod

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"
SMALL_PDF = SAMPLES / "i5379e.pdf"


def ollama_ready() -> bool:
    try:
        out = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    if out.returncode != 0:
        return False
    return "nomic-embed-text" in out.stdout and "llama3.2" in out.stdout


@pytest.mark.skipif(not ollama_ready(), reason="ollama or models absent — skipping real-model integration")
def test_ingest_and_query_real_models(tmp_path, monkeypatch):
    chroma_dir = tmp_path / "chroma"
    monkeypatch.setenv("LCRAG_CHROMA_DIR", str(chroma_dir))
    chunks = ingest_mod.ingest(str(SMALL_PDF))
    assert chunks > 0
    store = pipeline.load_chroma(pipeline.build_embeddings(), persist_dir=chroma_dir)
    assert store._collection.count() == chunks  # noqa: SLF001

    answer = "".join(query_mod.query("what is this document about?"))
    assert answer.strip(), "real-model query returned an empty answer"

    hits = query_mod.sources("what is this document about?")
    assert hits, "real-model retrieval returned no sources"
