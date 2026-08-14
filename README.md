# Memory in LLM Agents

A hands-on, progressive exploration of memory architectures for LLM-based conversational agents, built with [LangGraph](https://langchain-ai.github.io/langgraph/) and [LangChain](https://python.langchain.com/). Each notebook builds on the last — starting with a stateless chatbot and ending with a persistent, deduplicated, Postgres-backed long-term memory system.

## Why this project

LLMs are stateless by default — every call is a blank slate. Any agent that needs to hold a conversation, remember a user across sessions, or manage a growing context window has to solve **memory** explicitly. This project implements and compares the core patterns for doing that:

- **Short-Term Memory (STM):** memory scoped to a single conversation thread
- **Long-Term Memory (LTM):** memory that persists and is retrievable across sessions

## What's inside

| # | Notebook | What it covers |
|---|----------|-----------------|
| 1 | `1_stm.ipynb` | Baseline stateless agent vs. thread-scoped memory using LangGraph's `InMemorySaver` checkpointer |
| 2 | `2_stm_persistence.ipynb` | Swapping the in-memory checkpointer for `PostgresSaver` so conversation state survives process restarts |
| 3 | `3_stm_trimming.ipynb` | Keeping context within a token budget using `trim_messages` with an approximate token counter |
| 4 | `4_stm_deletion.ipynb` | Explicitly pruning old messages from graph state with `RemoveMessage` once a message-count threshold is hit |
| 5 | `5_stm_summarization.ipynb` | Rolling summarization — condensing older turns into a running summary while keeping the last few messages verbatim |
| 6 | `6_ltm_basics.ipynb` | Core long-term memory primitives: `InMemoryStore`, namespacing per user, and semantic search over stored memories using OpenAI embeddings |
| 7 | `7_ltm_implementation.ipynb` | Four progressively richer LTM agents: read-only memory-aware chat, write-only memory extraction, duplicate-aware memory writes, and a merged read+write workflow |
| 8 | `8_ltm_postgres.ipynb` | Taking the merged LTM workflow to production-style persistence with `PostgresStore`, verified by re-reading memories in a fresh session |

## Architecture

```mermaid
flowchart TD
    U[User Message] --> G[LangGraph StateGraph]

    subgraph STM["Short-Term Memory — Thread-Scoped"]
        direction TB
        CP["Checkpointer<br/>InMemorySaver / PostgresSaver"]
        T1["Trimming<br/>trim_messages + token budget"]
        T2["Deletion<br/>RemoveMessage after N messages"]
        T3["Summarization<br/>rolling summary + last 2 msgs verbatim"]
        CP --> T1
        CP --> T2
        CP --> T3
    end

    subgraph LTM["Long-Term Memory — Cross-Session"]
        direction TB
        R["remember node<br/>LLM extracts atomic facts"]
        DEC{"Structured Decision<br/>MemoryDecision / MemoryItem"}
        DUP{"is_new?<br/>dedupe vs existing memory"}
        STORE[("Memory Store<br/>InMemoryStore / PostgresStore<br/>namespaced by user_id")]
        SEARCH["Semantic Search<br/>OpenAI Embeddings<br/>text-embedding-3-small"]

        R --> DEC
        DEC --> DUP
        DUP -->|true| STORE
        DUP -->|false, discard| X[No write]
        STORE --> SEARCH
    end

    G --> STM
    G --> R
    SEARCH --> C["chat node<br/>personalizes response using retrieved memory"]
    T1 --> C
    T2 --> C
    T3 --> C

    C --> LLM["gpt-4o-mini"]
    LLM --> Resp[Response to User]
```

## Architecture patterns implemented

**Short-term memory**
- Thread-scoped state via LangGraph checkpointers (`InMemorySaver`, `PostgresSaver`)
- Token-budget-aware trimming (`trim_messages` + `count_tokens_approximately`)
- Manual message deletion once a size threshold is exceeded
- LLM-generated rolling summarization, replacing old messages with a compact summary node

**Long-term memory**
- Namespaced, per-user key-value memory store (`InMemoryStore` / `PostgresStore`)
- Semantic retrieval over stored memories using OpenAI embeddings (`text-embedding-3-small`)
- Structured-output LLM extraction of atomic, user-specific facts (identity, preferences, ongoing projects) via Pydantic schemas (`MemoryDecision`, `MemoryItem`)
- Duplicate-aware writes — the extraction LLM compares new statements against existing memory and only persists genuinely new information
- A two-node LangGraph pipeline (`remember` → `chat`) that reads memory to personalize responses and writes new memory in the same turn

## Tech stack

- **Orchestration:** LangGraph (`StateGraph`, checkpointers, stores)
- **LLM framework:** LangChain (`langchain-openai`)
- **Models:** OpenAI `gpt-4o-mini` (chat + structured extraction), `text-embedding-3-small` (semantic search)
- **Persistence:** PostgreSQL via `langgraph-checkpoint-postgres` and `langgraph.store.postgres`, containerized with Docker Compose
- **Validation:** Pydantic (structured LLM outputs for memory decisions)

## Getting started

### Prerequisites
- Python 3.11+
- Docker (for the Postgres backend used in the persistence notebooks)
- An OpenAI API key

### Setup

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd memory-in-llms

# 2. Install dependencies
pip install -U langgraph langgraph-checkpoint-postgres "psycopg[binary,pool]" langchain-openai python-dotenv

# 3. Set your OpenAI key
echo "OPENAI_API_KEY=sk-..." > .env

# 4. Start Postgres (required for notebooks 2 and 8)
docker compose up -d
```

Postgres will be available at `localhost:5442` (mapped from the container's `5432`), with credentials `postgres` / `postgres`.

### Running

Open any notebook in Jupyter and run top to bottom:

```bash
jupyter notebook
```

Notebooks are numbered in the order they're meant to be explored — each introduces one new concept on top of the last.

## Project structure
