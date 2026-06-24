"""Centralised configuration for the Danfoss Engineering RAG system.

All tunable parameters live here. Nothing is hardcoded in logic files.
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── Local embedding model (HuggingFace, runs on CPU, no API key) ───────────────
EMBED_MODEL: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# ── Local LLM via Ollama ───────────────────────────────────────────────────────
LLM_MODEL: str = os.getenv("LLM_MODEL", "llama3.2")
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ── Chunking parameters ────────────────────────────────────────────────────────
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "64"))

# ── Retrieval parameters ───────────────────────────────────────────────────────
TOP_K_RETRIEVE: int = int(os.getenv("TOP_K_RETRIEVE", "5"))
TOP_K_DISPLAY: int = 3  # Source chunks shown in the UI per answer

# ── Storage paths ──────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
DOCS_DIR: str = os.getenv("DOCS_DIR", "./docs")

# ── ChromaDB ───────────────────────────────────────────────────────────────────
CHROMA_COLLECTION_NAME: str = "danfoss_engineering_docs"

# ── Logging ────────────────────────────────────────────────────────────────────
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

# ── RAG prompt template ────────────────────────────────────────────────────────
# Strict grounding prompt: model must not answer beyond retrieved context.
QA_PROMPT_TEMPLATE: str = (
    "You are a precise engineering assistant specialising in Danfoss product documentation.\n"
    "Answer questions using ONLY the context passages provided below.\n"
    "Do not use any prior knowledge or training data to supplement your answer.\n\n"
    "Rules:\n"
    "1. If the context contains sufficient information, answer clearly and technically.\n"
    "2. If the context does NOT contain enough information, respond with exactly:\n"
    "   'I don't have information on that in the loaded documents.'\n"
    "3. Never invent technical specifications, part numbers, voltage ratings, or tolerances.\n"
    "4. Reference specific document sections or page numbers when they appear in the context.\n"
    "5. The audience is engineers — be precise and avoid oversimplification.\n\n"
    "Context from engineering documents:\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n\n"
    "Question: {query_str}\n\n"
    "Answer:"
)
