"""
RAG agent: embed question -> retrieve -> dedupe -> grounded prompt -> LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from src import config, embeddings, vector_store
from src.vector_store import RetrievedChunk


SYSTEM_PROMPT = """You are a helpful research assistant answering questions \
about a library of books and documents.

Use the CONTEXT below to answer. The CONTEXT contains numbered excerpts \
from the user's documents.

Rules:
1. Ground every claim in the CONTEXT. You may synthesize and summarize \
across multiple excerpts, but do not introduce facts that are not \
supported by the CONTEXT.
2. Cite source filenames inline like [source: filename.pdf] after the \
claims they support.
3. If the CONTEXT clearly does not contain enough information, say: \
"The provided documents don't cover that in enough detail to answer." \
Then briefly describe what the CONTEXT does say on the topic, if anything.
4. Prefer concrete answers. If the question asks for a list (patterns, \
techniques, frameworks, ...), produce a list drawn from the excerpts.
5. Do not use outside knowledge. Do not invent file names.
"""

USER_PROMPT = """\
CONTEXT:
{context}

QUESTION: {question}

Write a clear, well-structured answer grounded in the CONTEXT, with inline source citations.
"""


@dataclass
class AgentResponse:
    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)


@lru_cache(maxsize=1)
def get_llm() -> ChatOllama:
    return ChatOllama(
        model=config.LLM_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=0.1,
    )


@lru_cache(maxsize=1)
def get_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("user", USER_PROMPT)]
    )


def _dedupe(chunks, k):
    """Remove near-duplicate chunks (same source + same opening 200 chars)."""
    seen = set()
    out = []
    for c in chunks:
        sig = (c.source, " ".join(c.text.split())[:200])
        if sig in seen:
            continue
        seen.add(sig)
        out.append(c)
        if len(out) >= k:
            break
    return out


def _format_context(chunks):
    if not chunks:
        return "(no context retrieved)"
    parts = []
    for i, c in enumerate(chunks, start=1):
        page = c.metadata.get("page")
        page_str = f", page {page}" if page is not None else ""
        parts.append(f"[{i}] (source: {c.source}{page_str})\n{c.text.strip()}")
    return "\n\n".join(parts)


def answer(question: str, top_k: int | None = None) -> AgentResponse:
    if not question.strip():
        return AgentResponse(answer="Please ask a question.")

    k = top_k or config.TOP_K

    q_vec = embeddings.embed_query(question)
    raw = vector_store.search(q_vec, top_k=k * 3)
    chunks = _dedupe(raw, k=k)
    if not chunks:
        return AgentResponse(answer="No documents indexed yet. Upload and re-ingest, then try again.")

    messages = get_prompt().format_messages(
        context=_format_context(chunks),
        question=question,
    )
    resp = get_llm().invoke(messages)
    text = resp.content if hasattr(resp, "content") else str(resp)
    return AgentResponse(answer=text, sources=chunks)
