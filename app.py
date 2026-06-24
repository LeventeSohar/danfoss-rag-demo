"""Danfoss Engineering Knowledge Assistant — Streamlit chat interface.

Entry point: `streamlit run app.py`

The UI provides:
  - A persistent chat interface with full message history.
  - A sidebar listing loaded documents and their page counts.
  - A collapsible Sources expander under each assistant response showing
    the top-3 retrieved chunks with filename, page, and excerpt.
  - Re-ingest and Clear Chat controls in the sidebar.
  - Automatic first-run ingestion when PDFs are present but no vector store exists.
"""

import logging
import urllib.request

import streamlit as st
from dotenv import load_dotenv

# load_dotenv must run before any config import that reads env vars
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── Page config (must be the first Streamlit call) ────────────────────────────
st.set_page_config(
    page_title="Danfoss Engineering Knowledge Assistant",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Ollama connectivity guard ─────────────────────────────────────────────────
# Check before importing rag modules so we get a clean error, not a traceback.
from rag.config import DOCS_DIR, OLLAMA_BASE_URL, TOP_K_DISPLAY  # noqa: E402

try:
    urllib.request.urlopen(OLLAMA_BASE_URL, timeout=3)
except Exception:
    st.error(
        f"**Ollama is not running.**\n\n"
        f"Start it in a terminal, then refresh this page:\n"
        f"```\nollama serve\n```\n\n"
        f"Also make sure the model is pulled:\n"
        f"```\nollama pull llama3.2\n```"
    )
    st.stop()
from rag.ingest import (  # noqa: E402
    IngestResult,
    get_document_info,
    get_pdf_paths,
    ingest_documents,
    ingest_in_progress,
    vector_store_exists,
)
from rag.retriever import RAGResponse, RAGRetriever  # noqa: E402


# ── Helper functions ──────────────────────────────────────────────────────────

def _render_sources(sources: list[dict]) -> None:
    """Render the collapsible Sources expander below an assistant message.

    Args:
        sources: List of source dicts with keys filename, page_number,
                 chunk_index, excerpt, score.
    """
    if not sources:
        return

    display_sources = sources[:TOP_K_DISPLAY]
    with st.expander(f"Sources — {len(display_sources)} of {len(sources)} retrieved chunks", expanded=False):
        for i, src in enumerate(display_sources, start=1):
            st.markdown(
                f"**{i}. `{src['filename']}`** &nbsp;·&nbsp; "
                f"Page {src['page_number']} &nbsp;·&nbsp; "
                f"Chunk #{src['chunk_index']} &nbsp;·&nbsp; "
                f"Score: `{src['score']}`"
            )
            st.markdown(
                f"<blockquote style='font-size:0.85em;color:#555;border-left:3px solid "
                f"#d62b2b;padding-left:0.75em'>{src['excerpt']}</blockquote>",
                unsafe_allow_html=True,
            )
            if i < len(display_sources):
                st.markdown("---")


@st.cache_resource(show_spinner=False)
def _load_retriever() -> RAGRetriever | None:
    """Instantiate and cache the RAGRetriever for the lifetime of the Streamlit session."""
    try:
        return RAGRetriever()
    except Exception as exc:
        logger.error("Failed to initialise retriever: %s", exc)
        return None


def _run_ingestion() -> None:
    """Trigger document ingestion and update session state on success."""
    with st.spinner("Ingesting documents — splitting into chunks and embedding via OpenAI…"):
        result: IngestResult = ingest_documents(DOCS_DIR)

    if result.success:
        st.session_state.ingestion_done = True
        st.cache_resource.clear()  # Force retriever rebuild with new vectors
        total = result.total_chunks
        n_docs = len(result.documents)
        st.success(f"Ingested {n_docs} document(s) → {total} chunks stored in ChromaDB.")
        st.rerun()
    else:
        st.error(f"Ingestion failed: {result.error}")


# ── Session state initialisation ──────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

if "ingestion_done" not in st.session_state:
    st.session_state.ingestion_done = vector_store_exists()


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        "<h2 style='margin-top:0'>⚙️ Danfoss RAG Demo</h2>",
        unsafe_allow_html=True,
    )

    # Vector store status badge
    if st.session_state.ingestion_done:
        st.success("Vector store: ready", icon="✅")
    else:
        st.warning("Vector store: not ready", icon="⚠️")

    st.markdown("---")
    st.markdown("### Loaded Documents")

    pdf_paths = get_pdf_paths(DOCS_DIR)
    if not pdf_paths:
        st.info(
            "No PDFs found in `/docs`.\n\n"
            "Drop engineering documents there and click **Re-ingest Docs**."
        )
    else:
        doc_info = get_document_info(DOCS_DIR)
        for d in doc_info:
            st.markdown(
                f"📄 **{d['name']}**  \n"
                f"&nbsp;&nbsp;&nbsp;&nbsp;{d['pages']} pages · {d['size_mb']} MB"
            )

    st.markdown("---")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Re-ingest Docs", use_container_width=True, type="primary"):
            _run_ingestion()
    with col_b:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.markdown("---")
    st.caption(
        "**Stack:** LlamaIndex · ChromaDB · Ollama  \n"
        "**Embedding:** BAAI/bge-small-en-v1.5 (local)  \n"
        "**LLM:** llama3.2 via Ollama (local)  \n"
        "**Chunking:** 512 tokens / 64 overlap  \n"
        "**Cost:** $0.00"
    )


# ── Main panel ────────────────────────────────────────────────────────────────

st.title("⚙️ Danfoss Engineering Knowledge Assistant")
st.caption(
    "Ask questions about the loaded engineering documents. "
    "Every answer is grounded in retrieved content — sources are shown below each response."
)

# ── Auto-ingest on first run ──────────────────────────────────────────────────

if not st.session_state.ingestion_done:
    if ingest_in_progress():
        st.info("Ingestion is already running in another session — please wait and refresh.")
        st.stop()
    pdf_paths = get_pdf_paths(DOCS_DIR)
    if pdf_paths:
        st.info(
            f"Found **{len(pdf_paths)} PDF(s)** in `/docs` — running first-time ingestion.  \n"
            "Documents will be chunked, embedded, and stored locally. "
            "This only happens once."
        )
        _run_ingestion()
    else:
        st.warning(
            "**No documents loaded.**  \n\n"
            "Drop Danfoss engineering PDFs into the `/docs` folder, "
            "then click **Re-ingest Docs** in the sidebar."
        )
        st.stop()

# ── Load retriever ────────────────────────────────────────────────────────────

retriever = _load_retriever()
if retriever is None:
    st.error(
        "Could not initialise the retrieval engine.  \n"
        "Verify your OPENAI_API_KEY and that document ingestion has completed."
    )
    st.stop()

# ── Render chat history ───────────────────────────────────────────────────────

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            _render_sources(message["sources"])

# ── Chat input ────────────────────────────────────────────────────────────────

if prompt := st.chat_input("Ask a question about the engineering documents…"):

    # Render user message immediately
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and render assistant response
    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant sections and generating answer…"):
            rag_response: RAGResponse = retriever.query(prompt)

        st.markdown(rag_response.answer)

        sources_data = [
            {
                "filename": s.filename,
                "page_number": s.page_number,
                "chunk_index": s.chunk_index,
                "excerpt": s.excerpt,
                "score": s.score,
            }
            for s in rag_response.sources
        ]
        _render_sources(sources_data)

    # Persist to session state for history rendering on next rerun
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": rag_response.answer,
            "sources": sources_data,
        }
    )
