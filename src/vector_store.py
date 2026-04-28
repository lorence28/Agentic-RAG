"""
Qdrant vector-store helpers.

Anything that touches the Qdrant database goes through here:
  - ensuring the collection exists
  - upserting vectors with payloads
  - similarity search
  - admin tasks (count, reset, list sources)

Keeping all DB calls in one module means we can swap out Qdrant for
another vector DB later without rewriting the agent or ingestion code.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from src import config


# ── Result shape returned by `search` ───────────────────────────────
@dataclass
class RetrievedChunk:
    text: str
    source: str          # filename
    score: float         # similarity score (higher = more similar w/ COSINE)
    metadata: dict       # the rest of the payload (page number, etc.)


# ── Client ──────────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    """Return a cached Qdrant client pointed at config.QDRANT_URL."""
    return QdrantClient(url=config.QDRANT_URL)


# ── Collection lifecycle ────────────────────────────────────────────
def ensure_collection() -> None:
    """
    Create the collection if it doesn't exist.

    A Qdrant collection requires you to declare the vector dimension
    and distance metric up front. We use COSINE because it's the
    standard for text embeddings.
    """
    client = get_client()
    existing = {c.name for c in client.get_collections().collections}
    if config.QDRANT_COLLECTION in existing:
        return

    client.create_collection(
        collection_name=config.QDRANT_COLLECTION,
        vectors_config=qmodels.VectorParams(
            size=config.EMBEDDING_DIM,
            distance=qmodels.Distance.COSINE,
        ),
    )


def reset_collection() -> None:
    """Delete & recreate the collection. Useful when re-ingesting."""
    client = get_client()
    client.delete_collection(collection_name=config.QDRANT_COLLECTION)
    ensure_collection()


def count() -> int:
    """How many vectors are stored?"""
    client = get_client()
    try:
        return client.count(
            collection_name=config.QDRANT_COLLECTION,
            exact=True,
        ).count
    except Exception:
        return 0


# ── Writes ──────────────────────────────────────────────────────────
def upsert(
    *,
    vectors: list[list[float]],
    texts: list[str],
    metadatas: list[dict[str, Any]],
) -> int:
    """
    Insert (or update) a batch of vectors.

    Each vector is paired with a payload that contains:
      - text:   the original chunk (so we can show it back to the user)
      - source: the filename it came from (for citations)
      - ...plus any other metadata (page numbers, chunk index, etc.)
    """
    assert len(vectors) == len(texts) == len(metadatas), (
        "vectors, texts and metadatas must be the same length"
    )

    points = []
    for vec, text, meta in zip(vectors, texts, metadatas):
        payload = {"text": text, **meta}
        points.append(
            qmodels.PointStruct(
                id=str(uuid.uuid4()),
                vector=vec,
                payload=payload,
            )
        )

    get_client().upsert(
        collection_name=config.QDRANT_COLLECTION,
        points=points,
    )
    return len(points)


# ── Reads ───────────────────────────────────────────────────────────
def search(query_vector: list[float], top_k: int | None = None) -> list[RetrievedChunk]:
    """
    Return the top-k most similar chunks to the query vector.

    Uses Qdrant's `query_points` API (the older `search` method was
    removed in qdrant-client >= 1.12). The response object exposes
    the hit list under `.points`.
    """
    k = top_k or config.TOP_K
    response = get_client().query_points(
        collection_name=config.QDRANT_COLLECTION,
        query=query_vector,
        limit=k,
        with_payload=True,
    )
    results: list[RetrievedChunk] = []
    for h in response.points:
        payload = dict(h.payload or {})
        text = payload.pop("text", "")
        source = payload.pop("source", "unknown")
        results.append(
            RetrievedChunk(
                text=text,
                source=source,
                score=float(h.score),
                metadata=payload,
            )
        )
    return results


def list_sources() -> list[str]:
    """Return distinct source filenames currently in the collection."""
    client = get_client()
    seen: set[str] = set()
    next_offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=config.QDRANT_COLLECTION,
            limit=256,
            with_payload=True,
            offset=next_offset,
        )
        for p in points:
            src = (p.payload or {}).get("source")
            if src:
                seen.add(src)
        if next_offset is None:
            break
    return sorted(seen)
