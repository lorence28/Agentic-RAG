"""
Document ingestion pipeline.

Stages:
  1. LOAD  — read raw text from a file (different loader per format).
  2. SPLIT — break the text into small overlapping chunks.
  3. EMBED — turn each chunk into a vector via Ollama.
  4. STORE — upsert vectors + payload into Qdrant.

The public entry points are:
  - ingest_file(path)         → ingest a single file
  - ingest_directory(path)    → ingest every supported file under a folder
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config, embeddings, vector_store


# ── 1. LOAD ─────────────────────────────────────────────────────────
SUPPORTED_EXT = {".pdf", ".txt", ".md", ".docx"}


def _load(path: Path) -> list[tuple[str, dict]]:
    """
    Load a single file → list of (text, metadata) tuples.

    Multiple tuples come back for multi-page formats like PDFs (one per page).
    Metadata always includes 'source' (filename) and may include 'page'.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
        docs = loader.load()
        return [
            (d.page_content, {"source": path.name, "page": d.metadata.get("page", 0)})
            for d in docs
        ]
    if suffix == ".docx":
        loader = Docx2txtLoader(str(path))
        docs = loader.load()
        return [(d.page_content, {"source": path.name}) for d in docs]
    if suffix in {".txt", ".md"}:
        loader = TextLoader(str(path), encoding="utf-8")
        docs = loader.load()
        return [(d.page_content, {"source": path.name}) for d in docs]
    raise ValueError(f"Unsupported file type: {suffix}")


# ── 2. SPLIT ────────────────────────────────────────────────────────
def _make_splitter() -> RecursiveCharacterTextSplitter:
    """
    Recursive splitter — tries paragraph breaks first, then sentences,
    then words, then characters. Keeps chunks coherent.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


# ── 3 + 4. EMBED + STORE ────────────────────────────────────────────
def _embed_and_store(chunks: list[tuple[str, dict]]) -> int:
    """Embed chunks in one batch, then upsert. Returns count stored."""
    if not chunks:
        return 0

    texts = [c[0] for c in chunks]
    metas = [c[1] for c in chunks]

    vectors = embeddings.embed_documents(texts)
    return vector_store.upsert(vectors=vectors, texts=texts, metadatas=metas)


# ── Public API ──────────────────────────────────────────────────────
def ingest_file(path: str | Path) -> dict:
    """
    Ingest a single file. Returns a small report:
      {file, chunks, status}
    """
    p = Path(path)
    if not p.exists():
        return {"file": str(p), "chunks": 0, "status": f"missing: {p}"}
    if p.suffix.lower() not in SUPPORTED_EXT:
        return {"file": p.name, "chunks": 0, "status": f"skipped (unsupported: {p.suffix})"}

    vector_store.ensure_collection()

    raw = _load(p)                                     # 1. load
    splitter = _make_splitter()
    chunks: list[tuple[str, dict]] = []
    for idx, (text, meta) in enumerate(raw):
        for chunk_idx, chunk in enumerate(splitter.split_text(text)):
            chunks.append((chunk, {**meta, "chunk": f"{idx}.{chunk_idx}"}))   # 2. split

    n = _embed_and_store(chunks)                       # 3+4. embed + store
    return {"file": p.name, "chunks": n, "status": "ok"}


def ingest_directory(path: str | Path = None) -> list[dict]:
    """
    Ingest every supported file in a directory (defaults to ./documents).
    Returns a list of per-file reports.
    """
    folder = Path(path) if path else config.DOCUMENTS_DIR
    reports: list[dict] = []
    for file in sorted(folder.iterdir()):
        if file.is_file() and file.suffix.lower() in SUPPORTED_EXT:
            reports.append(ingest_file(file))
    return reports


def ingest_uploaded(filename: str, data: bytes) -> dict:
    """
    Ingest an in-memory file (used by the Streamlit upload widget).
    Saves a copy into the documents/ folder for traceability, then ingests it.
    """
    target = config.DOCUMENTS_DIR / filename
    target.write_bytes(data)
    return ingest_file(target)
