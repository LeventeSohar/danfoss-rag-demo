"""RAG query pipeline: question → embed → retrieve → generate → return answer + sources.

The RAGRetriever class is designed to be instantiated once per Streamlit session
(via @st.cache_resource) and reused across all queries.
"""

import logging
from dataclasses import dataclass, field

import chromadb
from llama_index.core import PromptTemplate, Settings, VectorStoreIndex
from llama_index.core.storage.storage_context import StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from rag.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    EMBED_MODEL,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    QA_PROMPT_TEMPLATE,
    TOP_K_RETRIEVE,
)

logger = logging.getLogger(__name__)


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class SourceChunk:
    """A single retrieved chunk shown in the UI source expander."""

    filename: str
    page_number: str
    chunk_index: int
    excerpt: str
    score: float


@dataclass
class RAGResponse:
    """Full response returned to the Streamlit UI after a query."""

    answer: str
    sources: list[SourceChunk] = field(default_factory=list)
    query: str = ""


# ── Retriever ──────────────────────────────────────────────────────────────────

class RAGRetriever:
    """Wraps a LlamaIndex VectorStoreIndex backed by a persisted ChromaDB collection.

    On construction:
      - Connects to the existing ChromaDB collection on disk.
      - Configures LlamaIndex global settings (embeddings + LLM).
      - Builds a query engine with the strict engineering-domain prompt.

    The query engine uses response_mode="compact" which combines retrieved
    chunks into a single prompt call rather than multiple refine passes,
    giving faster and more cost-efficient responses for document Q&A.

    Raises:
        RuntimeError: If the ChromaDB collection does not exist (ingest not run yet).
        ValueError: If OPENAI_API_KEY is not set in the environment.
    """

    def __init__(self) -> None:
        import urllib.request

        try:
            urllib.request.urlopen(OLLAMA_BASE_URL, timeout=3)
        except Exception:
            raise RuntimeError(
                f"Ollama is not reachable at {OLLAMA_BASE_URL}. "
                "Start it with: ollama serve"
            )

        self._configure_settings()
        self._query_engine = self._build_query_engine()

    # ── Setup ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _configure_settings() -> None:
        """Set LlamaIndex global model settings (local HuggingFace embeddings + Ollama LLM)."""
        Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
        Settings.llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, request_timeout=120.0)

    def _build_query_engine(self):
        """Connect to ChromaDB, build the VectorStoreIndex, and return a query engine."""
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

        try:
            collection = client.get_collection(CHROMA_COLLECTION_NAME)
        except Exception as exc:
            raise RuntimeError(
                f"ChromaDB collection '{CHROMA_COLLECTION_NAME}' not found. "
                "Run document ingestion first (sidebar → Re-ingest Docs)."
            ) from exc

        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            storage_context=storage_context,
        )

        engine = index.as_query_engine(
            similarity_top_k=TOP_K_RETRIEVE,
            response_mode="compact",
        )

        # Override the default LlamaIndex prompt with our strict engineering prompt
        qa_prompt = PromptTemplate(QA_PROMPT_TEMPLATE)
        engine.update_prompts({"response_synthesizer:text_qa_template": qa_prompt})

        logger.info(
            "Query engine ready — %d vectors in store, top_k=%d",
            collection.count(),
            TOP_K_RETRIEVE,
        )
        return engine

    # ── Public API ─────────────────────────────────────────────────────────────

    def query(self, user_question: str) -> RAGResponse:
        """Execute a RAG query and return the generated answer with source citations.

        The pipeline:
          1. Embed the question via OpenAI text-embedding-3-small.
          2. Retrieve top-K chunks by cosine similarity from ChromaDB.
          3. Inject retrieved chunks into the QA prompt.
          4. Generate an answer via gpt-4o-mini.
          5. Return answer text + per-chunk source metadata.

        Args:
            user_question: Natural language question from the user.

        Returns:
            RAGResponse with the answer string and a list of SourceChunk objects.
        """
        question = user_question.strip()
        if not question:
            return RAGResponse(answer="Please enter a question.", query=user_question)

        logger.info("Processing query: %s", question)

        try:
            response = self._query_engine.query(question)
        except Exception as exc:
            logger.exception("Query engine call failed")
            return RAGResponse(
                answer=f"Query failed — {exc}. Check your OPENAI_API_KEY and network.",
                query=user_question,
            )

        sources: list[SourceChunk] = []
        for node_with_score in response.source_nodes:
            node = node_with_score.node
            meta = node.metadata
            # LlamaIndex stores the page as 'page_label' for PDFs
            page = str(meta.get("page_label", meta.get("page", "?")))
            sources.append(
                SourceChunk(
                    filename=meta.get("file_name", meta.get("filename", "Unknown")),
                    page_number=page,
                    chunk_index=int(meta.get("chunk_index", 0)),
                    excerpt=node.text[:500].strip(),
                    score=round(float(node_with_score.score or 0.0), 4),
                )
            )

        return RAGResponse(
            answer=str(response).strip(),
            sources=sources,
            query=user_question,
        )
