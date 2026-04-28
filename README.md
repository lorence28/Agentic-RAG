# Agentic RAG

A local, private Retrieval-Augmented Generation system.

![Agentic RAG screenshot](screenshot.png)

- **LLM:** Ollama (any local model — llama3.1, mistral, qwen2.5, …)
- **Vector DB:** Qdrant (in Docker)
- **Embeddings:** Ollama `nomic-embed-text`
- **UI:** Streamlit
- **Orchestration:** LangChain

Answers are *grounded* — the model is forced to use only your documents
and to cite source filenames inline.

---

## How it works

```
┌──────────────────┐
│ User uploads doc │
└────────┬─────────┘
         ▼
   load → split → embed (Ollama) → store (Qdrant)
                                          │
                                          ▼
                            ┌──────────────────────────┐
   user question ─► embed ─►│  Qdrant similarity search│
                            └──────────┬───────────────┘
                                       ▼
                       grounded prompt + chunks
                                       ▼
                                 Ollama LLM
                                       ▼
                            answer + cited sources
```

### File map

| File | Purpose |
|---|---|
| `docker-compose.yml` | Spins up Qdrant on `localhost:6333` |
| `requirements.txt` | Python dependencies |
| `.env.example` | Settings template (copy to `.env`) |
| `documents/` | Drop your files here |
| `src/config.py` | Loads `.env` and exposes constants |
| `src/embeddings.py` | Ollama embedder (used by ingest *and* agent) |
| `src/vector_store.py` | Qdrant client wrapper |
| `src/ingest.py` | `load → split → embed → store` pipeline |
| `src/agent.py` | `embed → retrieve → prompt → generate` |
| `ingest_docs.py` | CLI to ingest the `documents/` folder |
| `app.py` | Streamlit UI (chat + uploader) |

---

## Quickstart

### 1. Prerequisites

- **Docker Desktop** (running) — for Qdrant
- **Ollama** installed locally — <https://ollama.com>
- **Python 3.10+**

### 2. Pull the Ollama models

```bash
ollama pull nomic-embed-text     # embeddings (small, fast)
ollama pull llama3.1:8b          # the answering LLM (or any other)
```

Make sure Ollama is running:

```bash
ollama serve     # often already running as a service
```

### 3. Start Qdrant

From the project root:

```bash
docker compose up -d
```

Verify at <http://localhost:6333/dashboard>.

### 4. Set up Python

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 5. Configure

```bash
copy .env.example .env       # Windows
# or
cp .env.example .env         # macOS/Linux
```

Edit `.env` if you used a different LLM model name.

### 6. Add documents and ingest

Drop PDFs / TXT / MD / DOCX into `documents/`, then:

```bash
python ingest_docs.py
```

You'll see one line per file with the chunk count. Re-running is safe;
use `--reset` if you want a clean slate:

```bash
python ingest_docs.py --reset
```

### 7. Launch the UI

```bash
streamlit run app.py
```

Browser opens at <http://localhost:8501>. You can upload more documents
from the sidebar at any time, then ask questions in the chat box. Every
answer comes with an expandable **Sources** panel showing which chunks
the LLM used.

---

## Tweaking

All knobs live in `.env`:

- `LLM_MODEL` — change to any pulled Ollama model
- `EMBEDDING_MODEL` / `EMBEDDING_DIM` — must match the model. If you
  change the embedding model, **reset the collection** (`python
  ingest_docs.py --reset`) and re-ingest.
- `CHUNK_SIZE` / `CHUNK_OVERLAP` — bigger chunks = more context per
  retrieval but fewer distinct passages.
- `TOP_K` — how many chunks to feed the LLM after deduplication.
  6 is a good default; lower for terse answers, higher for broad
  synthesis questions. Retrieval pulls `TOP_K * 3` candidates and
  drops near-duplicates from the same source.

---

## Troubleshooting

**`Qdrant unreachable`**
→ `docker compose ps` should show qdrant running. If not: `docker compose up -d`.

**`ConnectionError` to Ollama**
→ Run `ollama list` — if empty or errors, start Ollama: `ollama serve`.

**Wrong embedding dimension**
→ The collection was created with one model; you switched. Run
`python ingest_docs.py --reset` and re-ingest.

**Slow first query**
→ Ollama lazy-loads the model into memory on first use. Subsequent
queries are fast.
