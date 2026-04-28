"""
Central configuration.

Loads variables from a `.env` file (if present) and exposes them as
plain Python constants. Every other module imports settings from here
so we never duplicate magic strings/numbers across the codebase.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ── Locate project root and load .env ───────────────────────────────
# __file__ → src/config.py, so .parent.parent is the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# ── Helpers ─────────────────────────────────────────────────────────
def _get(name: str, default: str) -> str:
    """Read an env var, falling back to a sensible default."""
    return os.getenv(name, default)


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        return default


# ── Ollama ──────────────────────────────────────────────────────────
OLLAMA_BASE_URL = _get("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = _get("LLM_MODEL", "llama3.1:8b")
EMBEDDING_MODEL = _get("EMBEDDING_MODEL", "nomic-embed-text")
EMBEDDING_DIM = _get_int("EMBEDDING_DIM", 768)

# ── Qdrant ──────────────────────────────────────────────────────────
QDRANT_URL = _get("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = _get("QDRANT_COLLECTION", "agentic_rag")

# ── Retrieval / chunking ────────────────────────────────────────────
CHUNK_SIZE = _get_int("CHUNK_SIZE", 800)
CHUNK_OVERLAP = _get_int("CHUNK_OVERLAP", 120)
TOP_K = _get_int("TOP_K", 6)

# ── Paths ───────────────────────────────────────────────────────────
DOCUMENTS_DIR = PROJECT_ROOT / "documents"
DOCUMENTS_DIR.mkdir(exist_ok=True)


def summary() -> str:
    """Pretty-print current config — handy for debugging."""
    return (
        "Agentic-RAG config\n"
        f"  Ollama URL ........ {OLLAMA_BASE_URL}\n"
        f"  LLM model ......... {LLM_MODEL}\n"
        f"  Embedding model ... {EMBEDDING_MODEL} ({EMBEDDING_DIM} dims)\n"
        f"  Qdrant URL ........ {QDRANT_URL}\n"
        f"  Collection ........ {QDRANT_COLLECTION}\n"
        f"  Chunk size/overlap  {CHUNK_SIZE}/{CHUNK_OVERLAP}\n"
        f"  Top K ............. {TOP_K}\n"
        f"  Documents dir ..... {DOCUMENTS_DIR}"
    )
