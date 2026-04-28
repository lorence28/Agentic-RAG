"""
Command-line ingestion.

Usage:
    python ingest_docs.py                # ingest everything in ./documents
    python ingest_docs.py path/to/file   # ingest a single file
    python ingest_docs.py --reset        # wipe collection and re-ingest

Run this AFTER you've started Qdrant (`docker compose up -d`)
and pulled the embedding model (`ollama pull nomic-embed-text`).
"""

from __future__ import annotations

import sys

from src import config, health, ingest, vector_store


def main(argv: list[str]) -> int:
    args = argv[1:]

    print(config.summary())
    print()

    # Fail fast with a clear message if Qdrant or Ollama are unreachable.
    if not health.preflight():
        return 2

    if "--reset" in args:
        print("Resetting collection...")
        vector_store.reset_collection()
        args = [a for a in args if a != "--reset"]

    if args:
        # Specific files
        reports = [ingest.ingest_file(p) for p in args]
    else:
        # Whole documents/ folder
        reports = ingest.ingest_directory()

    if not reports:
        print(f"No supported files found in {config.DOCUMENTS_DIR}")
        return 0

    print("Ingestion report:")
    for r in reports:
        print(f"  {r['file']:40s}  chunks={r['chunks']:>4d}  [{r['status']}]")

    total = vector_store.count()
    print(f"\nTotal vectors in collection: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
