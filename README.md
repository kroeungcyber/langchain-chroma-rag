# lcrag — RAG document Q&A with LangChain + Chroma

[![CI](https://github.com/kroeungcyber/langchain-chroma-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/kroeungcyber/langchain-chroma-rag/actions/workflows/ci.yml)

The **framework-stack comparison build** of
[secure-rag](https://github.com/kroeungcyber/secure-rag): same corpus (UN/FAO
policy PDFs), same local-models constraint (nothing leaves the machine), same
hybrid retrieval idea — but implemented with **LangChain** orchestration and
**Chroma** as the vector store instead of a hand-rolled agent loop and SQLite
`vec0`.

secure-rag's README documents why it deliberately *avoids* LangChain and
Chroma. This repo is the honest counterpoint: what does the framework path
actually buy you, and what does it cost? Both answers are below.

## Quick start

```bash
# 1. Install
cd ~/langchain-chroma-rag
python3 -m venv .venv && . .venv/bin/activate
pip install -e .

# 2. Make sure Ollama has the models (they're local, ~2.3GB first pull)
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# 3. Ingest the sample corpus
lcrag ingest data/samples/

# 4. Ask a question
lcrag query "What is the minimum age for hazardous work under the convention?"

# 5. See what's in the store
lcrag status
```

Answers stream token by token and print the retrieved source documents with
page metadata after the answer.

## Architecture

```mermaid
flowchart LR
    subgraph LangChain["LangChain pipeline"]
        LOAD["PyPDFLoader"] --> SPLIT["RecursiveCharacterTextSplitter<br/>512 tok / 64 overlap"]
        SPLIT --> EMB["OllamaEmbeddings<br/>nomic-embed-text"]
        EMB --> CHROMA[("Chroma<br/>persistent, on disk")]
        CHROMA --> RETR["EnsembleRetriever<br/>0.7 vector + 0.3 BM25"]
        SPLIT --> BM25["BM25Retriever"]
        BM25 --> RETR
        RETR --> CHAIN["LCEL chain<br/>prompt → ChatOllama → StrOutputParser"]
        Q["question"] --> CHAIN
        CHAIN --> ANS["streamed answer + sources"]
    end
```

One command line:

```python
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | PROMPT
    | ChatOllama(model="llama3.2:3b")
    | StrOutputParser()
)
```

## What LangChain + Chroma buy

- **~200 lines total** vs the hand-rolled equivalent. Loader, splitter,
  embeddings, vector store, retriever, and chain are all composed
  configuration, not written code.
- **EnsembleRetriever** gives vector + lexical hybrid search in one component
  (the same hybrid idea as secure-rag's RRF, one line here).
- **Chroma** persists the collection on disk with metadata filtering; a
  single directory (`~/.lcrag/chroma`) is the whole store, same portability
  story as secure-rag's single SQLite file.
- **Swappable parts.** Models, embeddings, splitter, and store are provider
  interfaces: `FakeEmbeddings` + `FakeListChatModel` make the whole pipeline
  unit-testable offline (see tests/), and swapping Ollama for a hosted model
  is an import change, not a rewrite.

## What it costs (honest trade-offs)

- **Dependency surface.** `pip install -e .` pulls langchain-core, community,
  chroma, and ollama packages (~150MB of wheels) — roughly 30× secure-rag's
  dependency tree for the same job. In an air-gapped field office that's real
  overhead.
- **Chunking fit.** `RecursiveCharacterTextSplitter` has no heading
  breadcrumbs; chunks lose their section context (secure-rag's custom
  chunker keeps them). Same 512/64 numbers here, so retrieval precision on
  legal documents is slightly weaker.
- **Heavier runtime.** Chroma keeps a full embeddings DB plus metadata in a
  separate format; secure-rag's answer lives in one SQLite file that also
  holds the audit log and command history.
- **Version churn.** LangChain 1.x moved `ChatOllama` to `langchain-ollama`,
  `Chroma` to `langchain-chroma`, loaders to `langchain-community` — the
  imports you learn today move tomorrow. The hand-rolled loop in secure-rag
  has three stable dependencies.

## The comparison in one table

| | secure-rag (hand-rolled) | this repo (LangChain + Chroma) |
|---|---|---|
| Agent/chain | custom ReAct loop | LCEL chain |
| Vector store | SQLite `vec0` | Chroma (persistent) |
| Hybrid search | RRF over vec0 + FTS5 | EnsembleRetriever (vector + BM25) |
| Chunker | heading-aware custom | RecursiveCharacterTextSplitter |
| Embeddings | Ollama nomic-embed-text | OllamaEmbeddings nomic-embed-text |
| Chat | Ollama llama3.2:3b | ChatOllama llama3.2:3b |
| Tests without models | skip-when-Ollama-absent | fake embeddings + fake LLM, always green |
| Python deps | ~8 direct | ~10 direct, ~150MB installed |
| Governance (PROGRAM.md) | yes, central control file | no (pipeline is data, not agent) |

## Configuration

Environment variables (no config file needed — defaults match secure-rag's
PROGRAM.md):

| Variable | Default | What it does |
|---|---|---|
| `LCRAG_CHAT_MODEL` | `llama3.2:3b` | chat model for answers |
| `LCRAG_EMBED_MODEL` | `nomic-embed-text` | embedding model |
| `LCRAG_OLLAMA_HOST` | `http://localhost:11434` | Ollama endpoint |
| `LCRAG_CHROMA_DIR` | `~/.lcrag/chroma` | persistent Chroma directory |
| `LCRAG_COLLECTION` | `cso-policy-docs` | Chroma collection name |
| `LCRAG_CHUNK_SIZE` | `512` | splitter chunk size (tokens) |
| `LCRAG_CHUNK_OVERLAP` | `64` | splitter overlap (tokens) |
| `LCRAG_TOP_K` | `5` | documents per retriever |

## Tests

```bash
pytest -v    # all offline: FakeEmbeddings + FakeListChatModel, no Ollama, no network
```

`tests/test_integration.py` runs the full real-model path (real Ollama
embeddings + chat) and skips automatically when Ollama or the models are
absent — the same pattern as secure-rag's suite.

## Decisions

- **Chroma persistent client, not the server.** One directory on disk, zero
  extra processes to run in a field office — the same constraint that led
  secure-rag to SQLite. A Chroma server deployment is one env-var change away
  for multi-user setups.
- **No LangGraph.** The chain has one linear hop (retrieve → answer), so LCEL
  alone is the right tool; LangGraph would add a state machine this problem
  doesn't have. If the pipeline ever branches (re-query on empty context,
  tool calls), that's the upgrade path.
- **Same chunk numbers as secure-rag (512/64).** Deliberate, so the
  comparison isn't confounded by chunking differences — the retrieval gap
  between the two repos is attributable to heading-aware chunking, not size.
- **No web UI here.** The differentiator is the pipeline stack, not the
  frontend; secure-rag owns the UI story. `lcrag` stays a CLI.
