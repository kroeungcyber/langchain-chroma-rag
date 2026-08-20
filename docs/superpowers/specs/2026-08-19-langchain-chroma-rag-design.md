# langchain-chroma-rag — LangChain + Chroma comparison build (backfilled spec)

Date: 2026-08-19
Status: **Backfilled (retro)** — documents shipped v0.1.0; no new decisions.

## One-liner

The framework-stack comparison build of `secure-rag`: same corpus (UN/FAO
policy PDFs), same local-models constraint (nothing leaves the machine), same
hybrid-retrieval idea — but implemented with **LangChain** orchestration and
**Chroma** instead of a hand-rolled ReAct loop and SQLite `vec0`.

## Problem

`secure-rag` deliberately avoids LangChain and Chroma; this repo is the honest
counterpoint — what does the framework path actually buy, and what does it cost?

## Goal

A working, tested RAG pipeline (~200 lines) that mirrors `secure-rag`'s
retrieval behaviour closely enough to compare the two stacks on the same corpus
and chunk numbers.

## Non-goals

- No web UI (CLI only — `secure-rag` owns the UI story).
- No LangGraph (the pipeline is a single linear retrieve→answer hop).

## Key decisions (already shipped)

1. **Chroma persistent client, not the server** — one directory on disk, zero
   extra processes in a field office.
2. **EnsembleRetriever (0.7 vector + 0.3 BM25)** — hybrid search in one
   component.
3. **Same chunk numbers as `secure-rag` (512 tokens / 64 overlap)** — deliberate,
   so the comparison isn't confounded by chunking; the retrieval gap is then
   attributable to heading-aware chunking, not size.
4. **LCEL chain, not LangGraph** — one linear hop: `context | PROMPT |
   ChatOllama | StrOutputParser`.
5. **FakeEmbeddings + FakeListChatModel** make the pipeline unit-testable
   offline (always green), with an integration test that skips when Ollama is
   absent.

## Implemented (shipped)

- `lcrag/` — loaders, splitter, embeddings, Chroma store, EnsembleRetriever,
  LCEL chain, CLI (`lcrag ingest/query/status`).
- `tests/` — offline unit tests + skip-when-Ollama-absent integration test.
