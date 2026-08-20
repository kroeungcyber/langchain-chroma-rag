# langchain-chroma-rag — Plan (backfilled, shipped v0.1.0)

Date: 2026-08-19
Status: Backfilled (retro) — records the workstreams that shipped, for the anchor.

1. Package scaffold — `pyproject.toml`, `lcrag` package, `lcrag` CLI entry.
2. Ingest pipeline — PyPDFLoader → RecursiveCharacterTextSplitter (512/64) →
   OllamaEmbeddings (nomic-embed-text) → persistent Chroma.
3. Retrieval — EnsembleRetriever (0.7 vector + 0.3 BM25) over Chroma.
4. Generation — LCEL chain (`context | PROMPT | ChatOllama | StrOutputParser`),
   streamed, with source metadata.
5. Tests — offline FakeEmbeddings + FakeListChatModel; integration skips without Ollama.
6. Docs — README with the "what it buys / what it costs" comparison table and
   the secure-rag-vs-langchain decision matrix.
