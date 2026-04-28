"""
Connectivity preflight checks.

Both Qdrant and Ollama are HTTP services — if either is down we want to
fail fast with a clear, actionable error message instead of a 30-line
httpx stack trace.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from dataclasses import dataclass

from src import config


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str

    def __str__(self) -> str:
        mark = "OK " if self.ok else "FAIL"
        return f"  [{mark}] {self.name:8s} {self.detail}"


def _http_get(url: str, timeout: float = 3.0) -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return (200 <= resp.status < 300), f"HTTP {resp.status} from {url}"
    except urllib.error.URLError as e:
        return False, f"{type(e).__name__}: {e.reason} ({url})"
    except Exception as e:
        return False, f"{type(e).__name__}: {e} ({url})"


def check_qdrant() -> CheckResult:
    ok, detail = _http_get(f"{config.QDRANT_URL}/collections")
    return CheckResult("Qdrant", ok, detail)


def check_ollama() -> CheckResult:
    ok, detail = _http_get(f"{config.OLLAMA_BASE_URL}/api/tags")
    if not ok:
        return CheckResult("Ollama", False, detail)

    # Verify the embedding model is actually pulled
    try:
        import json
        with urllib.request.urlopen(
            f"{config.OLLAMA_BASE_URL}/api/tags", timeout=3
        ) as resp:
            data = json.loads(resp.read())
        models = [m.get("name", "") for m in data.get("models", [])]
        # Ollama returns names like "nomic-embed-text:latest"
        wanted = config.EMBEDDING_MODEL
        if not any(m == wanted or m.startswith(wanted + ":") for m in models):
            return CheckResult(
                "Ollama",
                False,
                f"reachable, but embedding model '{wanted}' not pulled. "
                f"Run:  ollama pull {wanted}",
            )
        return CheckResult("Ollama", True, f"reachable, models pulled: {len(models)}")
    except Exception as e:
        return CheckResult("Ollama", False, f"could not parse /api/tags: {e}")


def preflight(verbose: bool = True) -> bool:
    """
    Run all checks. If anything fails, print actionable advice and
    return False. Caller decides whether to abort.
    """
    results = [check_qdrant(), check_ollama()]
    if verbose:
        print("Preflight checks:")
        for r in results:
            print(r)

    all_ok = all(r.ok for r in results)
    if not all_ok and verbose:
        print()
        print("Fix steps:")
        if not results[0].ok:
            print("  • Start Qdrant:  docker compose up -d")
            print(f"    Then verify:   curl {config.QDRANT_URL}/collections")
        if not results[1].ok:
            print("  • Start Ollama: make sure the Ollama app/service is running")
            print(f"    Then verify:   curl {config.OLLAMA_BASE_URL}/api/tags")
            print(f"  • Pull models:  ollama pull {config.EMBEDDING_MODEL}")
            print(f"                  ollama pull {config.LLM_MODEL}")
        print()
    return all_ok
