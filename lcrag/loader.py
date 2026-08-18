# lcrag/loader.py
from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_directory(path: str | Path) -> list[Document]:
    """Load every PDF under `path` with LangChain's PyPDFLoader.

    Accepts a single PDF file or a directory (searched recursively)."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"{root} does not exist")
    if root.is_file():
        files = [root] if root.suffix.lower() == ".pdf" else []
    else:
        files = sorted(root.rglob("*.pdf"))
    if not files:
        raise ValueError(f"no PDF files found under {root}")
    docs: list[Document] = []
    for pdf in files:
        loaded = PyPDFLoader(str(pdf)).load()
        for doc in loaded:
            doc.metadata["source"] = str(doc.metadata.get("source", pdf))
            doc.metadata["page"] = int(doc.metadata.get("page", 0))
        docs.extend(loaded)
    return docs
