# lcrag/config.py
from __future__ import annotations

from pathlib import Path

CHAT_MODEL_DEFAULT = "llama3.2:3b"
EMBED_MODEL_DEFAULT = "nomic-embed-text"
OLLAMA_HOST_DEFAULT = "http://localhost:11434"
CHROMA_DIR_DEFAULT = Path.home() / ".lcrag" / "chroma"
COLLECTION_DEFAULT = "cso-policy-docs"
CHUNK_SIZE_DEFAULT = 512
CHUNK_OVERLAP_DEFAULT = 64
TOP_K_DEFAULT = 5

PROMPT_TEMPLATE = """You answer questions about policy documents, reports, and \
legislation using only the provided context. If the context does not contain \
the answer, say so and do not guess.

Context:
{context}

Question: {question}

Answer:"""
