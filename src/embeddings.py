"""
Embedding model wrapper.

Why this exists as its own module:
  - The SAME embedding model must be used at ingest time (embedding
    documents) and at query time (embedding the user's question).
    Centralizing it here removes the risk of accidentally drifting.
  - LangChain's `OllamaEmbeddings` already exposes the right interface,
    but we wrap it so callers don't import LangChain directly.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_ollama import OllamaEmbeddings

from src import config


@lru_cache(maxsize=1)
def get_embedder() -> OllamaEmbeddings:
    """
    Return a cached OllamaEmbeddings instance.

    Cached because creating it is cheap but creating ONE per call would
    re-resolve config on every embed. Streamlit reruns the script on
    every interaction, so caching matters here.
    """
    return OllamaEmbeddings(
        model=config.EMBEDDING_MODEL,
        base_url=config.OLLAMA_BASE_URL,
    )


def embed_query(text: str) -> list[float]:
    """Embed a single query string. Returns a float vector."""
    return get_embedder().embed_query(text)


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed many documents in one call (more efficient)."""
    return get_embedder().embed_documents(texts)
