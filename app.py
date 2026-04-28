"""
Streamlit UI for the Agentic-RAG system.

Run with:  streamlit run app.py

Layout:
  ┌──────────────────────────────────────────┐
  │ Sidebar: status + document uploader      │
  ├──────────────────────────────────────────┤
  │ Chat history                             │
  │   - user messages                        │
  │   - assistant answers + expandable      │
  │     "Sources" panel                      │
  ├──────────────────────────────────────────┤
  │ Chat input box                           │
  └──────────────────────────────────────────┘
"""

from __future__ import annotations

import streamlit as st

from src import agent, config, ingest, vector_store


# ── Page setup ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agentic RAG",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Agentic RAG")
st.caption("Local Ollama LLM · Qdrant vector DB · grounded answers with citations")


# ── Helpers ─────────────────────────────────────────────────────────
def _check_qdrant() -> tuple[bool, str]:
    """Ping Qdrant. Return (ok, message)."""
    try:
        client = vector_store.get_client()
        client.get_collections()
        return True, "Qdrant reachable"
    except Exception as exc:
        return False, f"Qdrant unreachable: {exc}"


def _ensure_ready() -> None:
    """Make sure the collection exists (idempotent)."""
    try:
        vector_store.ensure_collection()
    except Exception as exc:
        st.sidebar.error(f"Could not create collection: {exc}")


# ── Sidebar: status + upload ────────────────────────────────────────
with st.sidebar:
    st.header("System status")

    qdrant_ok, qdrant_msg = _check_qdrant()
    if qdrant_ok:
        st.success(qdrant_msg)
        _ensure_ready()
        st.metric("Vectors stored", vector_store.count())
        sources = vector_store.list_sources()
        if sources:
            with st.expander(f"{len(sources)} indexed documents"):
                for s in sources:
                    st.markdown(f"- `{s}`")
    else:
        st.error(qdrant_msg)
        st.info("Start Qdrant with: `docker compose up -d`")

    st.divider()
    st.subheader("Configuration")
    st.code(config.summary(), language="text")

    st.divider()
    st.subheader("📤 Upload documents")
    st.caption("PDF, DOCX, TXT, or MD. Files are saved to ./documents and indexed.")
    uploads = st.file_uploader(
        "Drag files here",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if uploads and st.button("Ingest uploaded files", type="primary"):
        with st.spinner("Embedding and storing in Qdrant…"):
            for f in uploads:
                report = ingest.ingest_uploaded(f.name, f.getvalue())
                if report["status"] == "ok":
                    st.success(f"{report['file']}: {report['chunks']} chunks stored")
                else:
                    st.warning(f"{report['file']}: {report['status']}")
        st.rerun()

    st.divider()
    if st.button("⚠️  Reset vector DB"):
        vector_store.reset_collection()
        st.success("Collection reset. Re-ingest your documents.")
        st.rerun()


# ── Chat state ──────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []   # list of {"role", "content", "sources"?}


# ── Render past messages ────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📎 Sources ({len(msg['sources'])})"):
                for i, c in enumerate(msg["sources"], start=1):
                    page = c.metadata.get("page")
                    page_str = f" (page {page})" if page is not None else ""
                    st.markdown(
                        f"**[{i}] `{c.source}`{page_str}** "
                        f"— similarity: `{c.score:.3f}`"
                    )
                    st.caption(c.text[:600] + ("…" if len(c.text) > 600 else ""))


# ── Chat input ──────────────────────────────────────────────────────
question = st.chat_input("Ask something about your documents…")

if question:
    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate grounded answer
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and asking Ollama…"):
            try:
                response = agent.answer(question)
                st.markdown(response.answer)
                if response.sources:
                    with st.expander(f"📎 Sources ({len(response.sources)})"):
                        for i, c in enumerate(response.sources, start=1):
                            page = c.metadata.get("page")
                            page_str = f" (page {page})" if page is not None else ""
                            st.markdown(
                                f"**[{i}] `{c.source}`{page_str}** "
                                f"— similarity: `{c.score:.3f}`"
                            )
                            st.caption(c.text[:600] + ("…" if len(c.text) > 600 else ""))
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "sources": response.sources,
                    }
                )
            except Exception as exc:
                st.error(f"Something went wrong: {exc}")
                st.session_state.messages.append(
                    {"role": "assistant", "content": f"⚠️  Error: {exc}"}
                )
