#!/usr/bin/env python
"""CLI script to manually trigger document ingestion.

Usage:
    python scripts/ingest_docs.py
    python scripts/ingest_docs.py --docs-dir /path/to/custom/docs

Run this when:
  - You add new PDFs to /docs and want to re-index without opening the UI.
  - You want to pre-build the vector store before a demo.
  - You need to troubleshoot ingestion and see full log output.
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow importing from project root regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from rag.config import DOCS_DIR, LOG_LEVEL  # noqa: E402
from rag.ingest import ingest_documents  # noqa: E402

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Ingest engineering PDFs into the ChromaDB vector store."
    )
    parser.add_argument(
        "--docs-dir",
        default=DOCS_DIR,
        help=f"Directory containing PDF files (default: {DOCS_DIR})",
    )
    return parser.parse_args()


def main() -> int:
    """Run ingestion and print a summary. Returns exit code."""
    args = parse_args()
    docs_dir = args.docs_dir

    logger.info("=" * 60)
    logger.info("Danfoss RAG — Document Ingestion")
    logger.info("Docs directory : %s", docs_dir)
    logger.info("=" * 60)

    result = ingest_documents(docs_dir)

    if not result.success:
        logger.error("Ingestion FAILED: %s", result.error)
        return 1

    logger.info("=" * 60)
    logger.info("Ingestion SUCCESS")
    logger.info("Total chunks embedded : %d", result.total_chunks)
    logger.info("-" * 40)
    for doc in result.documents:
        logger.info(
            "  %-40s %4d pages  %5d chunks  %.2f MB",
            doc.name,
            doc.page_count,
            doc.chunk_count,
            doc.size_mb,
        )
    logger.info("=" * 60)
    logger.info("Vector store is ready. Run 'streamlit run app.py' to start the UI.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
