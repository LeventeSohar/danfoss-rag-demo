"""PDF ingestion pipeline: load → chunk → embed → persist to ChromaDB.

Called once at startup (or on demand) to build the vector store.
Subsequent app runs skip ingestion and load directly from disk.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.storage_context import StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from rag.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCS_DIR,
    EMBED_MODEL,
    LLM_MODEL,
    OLLAMA_BASE_URL,
)

logger = logging.getLogger(__name__)

_LOCK_FILE = Path(CHROMA_PERSIST_DIR) / ".ingest_in_progress"


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class DocumentInfo:
    """Metadata about a single ingested PDF."""

    name: str
    page_count: int
    chunk_count: int
    size_mb: float


@dataclass
class IngestResult:
    """Summary returned after a completed ingestion run."""

    documents: list[DocumentInfo] = field(default_factory=list)
    total_chunks: int = 0
    success: bool = False
    error: str | None = None


# ── Internal helpers ───────────────────────────────────────────────────────────

def _configure_llama_settings() -> None:
    """Apply global LlamaIndex model settings (local HuggingFace embeddings + Ollama LLM)."""
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    Settings.llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, request_timeout=120.0)
    Settings.chunk_size = CHUNK_SIZE
    Settings.chunk_overlap = CHUNK_OVERLAP


def _get_chroma_client() -> chromadb.PersistentClient:
    """Return a ChromaDB client backed by the configured persist directory."""
    Path(CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)


# ── Public API ─────────────────────────────────────────────────────────────────

def get_pdf_paths(docs_dir: str = DOCS_DIR) -> list[Path]:
    """Return sorted list of PDF paths found in docs_dir."""
    return sorted(Path(docs_dir).glob("*.pdf"))


def ingest_in_progress() -> bool:
    """Return True if an ingestion is currently running (lock file present)."""
    return _LOCK_FILE.exists()


def vector_store_exists() -> bool:
    """Return True when the ChromaDB collection exists and contains at least one vector."""
    try:
        client = _get_chroma_client()
        collection = client.get_collection(CHROMA_COLLECTION_NAME)
        return collection.count() > 0
    except Exception:
        return False


def get_document_info(docs_dir: str = DOCS_DIR) -> list[dict]:
    """Return page count and file size for every PDF in docs_dir.

    Args:
        docs_dir: Directory to scan for PDFs.

    Returns:
        List of dicts with keys: name, pages, size_mb.
    """
    from pypdf import PdfReader

    info: list[dict] = []
    for pdf_path in get_pdf_paths(docs_dir):
        try:
            reader = PdfReader(str(pdf_path))
            info.append(
                {
                    "name": pdf_path.name,
                    "pages": len(reader.pages),
                    "size_mb": round(pdf_path.stat().st_size / 1_048_576, 2),
                }
            )
        except Exception as exc:
            logger.warning("Could not read PDF metadata for %s: %s", pdf_path.name, exc)
    return info


def ingest_documents(docs_dir: str = DOCS_DIR) -> IngestResult:
    """Load PDFs, split into chunks, embed via OpenAI, and persist to ChromaDB.

    Steps:
      1. Validate that at least one PDF exists in docs_dir.
      2. Load pages via LlamaIndex SimpleDirectoryReader (preserves page metadata).
      3. Split pages into overlapping chunks with SentenceSplitter.
      4. Tag each chunk with a per-document chunk_index.
      5. Drop and recreate the ChromaDB collection (idempotent re-ingest).
      6. Build a VectorStoreIndex, which triggers OpenAI embedding calls.

    Args:
        docs_dir: Directory containing the PDF files to ingest.

    Returns:
        IngestResult with per-document statistics and overall success flag.
    """
    pdf_paths = get_pdf_paths(docs_dir)
    if not pdf_paths:
        return IngestResult(
            error=(
                f"No PDF files found in '{docs_dir}'. "
                "Drop engineering PDFs there and click Re-ingest."
            )
        )

    logger.info("Starting ingestion of %d PDF(s) from '%s'", len(pdf_paths), docs_dir)

    Path(CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    _LOCK_FILE.touch()
    try:
        _configure_llama_settings()

        # ── 1. Load raw document pages ─────────────────────────────────────────
        loader = SimpleDirectoryReader(
            input_dir=docs_dir,
            required_exts=[".pdf"],
            filename_as_id=True,
        )
        documents = loader.load_data()
        logger.info("Loaded %d raw document pages", len(documents))

        # ── 2. Chunk into nodes ────────────────────────────────────────────────
        splitter = SentenceSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        nodes = splitter.get_nodes_from_documents(documents, show_progress=True)
        logger.info("Split into %d chunks across all documents", len(nodes))

        # ── 3. Tag with per-document chunk index ───────────────────────────────
        chunk_counters: dict[str, int] = {}
        for node in nodes:
            fname = node.metadata.get("file_name", "unknown")
            chunk_counters.setdefault(fname, 0)
            node.metadata["chunk_index"] = chunk_counters[fname]
            chunk_counters[fname] += 1

        # ── 4. Rebuild ChromaDB collection (clean re-ingest) ───────────────────
        client = _get_chroma_client()
        try:
            client.delete_collection(CHROMA_COLLECTION_NAME)
            logger.info("Dropped existing ChromaDB collection for clean re-ingest")
        except Exception:
            pass  # Collection did not exist yet — that is fine
        collection = client.create_collection(CHROMA_COLLECTION_NAME)

        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        # ── 5. Embed and persist ───────────────────────────────────────────────
        VectorStoreIndex(nodes, storage_context=storage_context, show_progress=True)
        logger.info(
            "Ingestion complete — %d vectors persisted to '%s'",
            len(nodes),
            CHROMA_PERSIST_DIR,
        )

        # ── 6. Build result summary ────────────────────────────────────────────
        pdf_meta = {d["name"]: d for d in get_document_info(docs_dir)}
        doc_info_list = [
            DocumentInfo(
                name=fname,
                page_count=pdf_meta.get(fname, {}).get("pages", 0),
                chunk_count=count,
                size_mb=pdf_meta.get(fname, {}).get("size_mb", 0.0),
            )
            for fname, count in chunk_counters.items()
        ]

        return IngestResult(
            documents=doc_info_list,
            total_chunks=len(nodes),
            success=True,
        )

    except Exception as exc:
        logger.exception("Ingestion pipeline failed")
        return IngestResult(error=str(exc))

    finally:
        _LOCK_FILE.unlink(missing_ok=True)
