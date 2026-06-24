# Danfoss Engineering Knowledge Assistant

A retrieval-augmented generation (RAG) system that turns Danfoss engineering documentation into a queryable knowledge base. Engineers ask natural-language questions and receive answers grounded exclusively in retrieved document content — with precise citations showing which document, page, and section each answer came from. The system is designed to mirror the kind of internal knowledge retrieval tool described in the *AI Partner for Product Engineering* role: ingest proprietary engineering PDFs, surface relevant context on demand, and generate responses that engineers can trust because every claim is traceable to a source.

---

## Why OpenAI Was Replaced With Local Models

The original design used OpenAI's `text-embedding-3-small` for embeddings and `gpt-4o-mini` for generation. Both have been replaced with fully local alternatives so the system runs at zero cost with no API key and no data leaving the machine.

**Embeddings: `text-embedding-3-small` → `BAAI/bge-small-en-v1.5` (HuggingFace)**
BGE-small is a 33 M-parameter sentence-transformer model from BAAI. It produces 384-dimensional vectors and runs entirely on CPU — inference takes 10–50 ms per chunk depending on hardware. It scores comparably to OpenAI's small embedding model on MTEB retrieval benchmarks, which makes it a genuine like-for-like replacement rather than a quality compromise. The model downloads once from HuggingFace Hub (~130 MB) and is cached locally on first run.

**LLM: `gpt-4o-mini` → `llama3.2` via Ollama**
Ollama runs open-weight models locally with a single background process (`ollama serve`). Llama 3.2 (3B) is Meta's smallest instruction-tuned model — fast enough on a modern laptop CPU that response latency is acceptable for a demo (~5–15 s per query). For production or higher answer quality, swap to `mistral` or `llama3.1:8b` by changing one line in `.env`. Because the retrieval step provides all necessary context, the LLM only needs to read and rephrase retrieved passages — a task well within a 3B model's capability.

**Trade-offs acknowledged:**
- First run downloads ~130 MB of embedding weights and the Ollama model (~2 GB for llama3.2). Subsequent runs use cached files.
- Generation is slower than an API call (~5–15 s vs ~1–2 s). Acceptable for a demo, less so for a high-throughput production system.
- For a production deployment at Danfoss scale, a hosted model (Azure OpenAI, AWS Bedrock, or a self-hosted vLLM endpoint) would restore low latency while keeping data within the corporate boundary.

---

## Architecture

```mermaid
flowchart TD
    subgraph ingest ["📥 Ingestion Pipeline  (runs once, persists to disk)"]
        A["PDF Files\n/docs/*.pdf"] --> B["SimpleDirectoryReader\n(LlamaIndex)"]
        B --> C["SentenceSplitter\n512 tokens · 64 overlap"]
        C --> D["OpenAI Embeddings\ntext-embedding-3-small"]
        D --> E[("ChromaDB\nPersistent Vector Store\n./chroma_db")]
    end

    subgraph query ["🔍 Query Pipeline  (per request)"]
        F["User Question\n(Streamlit UI)"] --> G["Embed question\ntext-embedding-3-small"]
        G --> H["Top-5 cosine similarity\nretrieval"]
        E --> H
        H --> I["Retrieved Chunks\n+ metadata\n(filename · page · chunk_index)"]
        I --> J["gpt-4o-mini\nStrict engineering prompt"]
        J --> K["Answer text"]
    end

    subgraph ui ["🖥️ Streamlit UI"]
        K --> L["Chat response\n(streamed)"]
        I --> M["Sources expander\ntop-3 chunks · page · excerpt · score"]
    end
```

ASCII fallback (for environments without Mermaid rendering):

```
PDFs ──► SimpleDirectoryReader ──► SentenceSplitter ──► OpenAI Embeddings ──► ChromaDB
                                         (512 tok / 64 overlap)     (text-embedding-3-small)

User Query ──► Embed ──► ChromaDB similarity search ──► Top-5 chunks
                                                               │
                                                               ▼
                                                         gpt-4o-mini + strict prompt
                                                               │
                                                               ▼
                                                      Answer + cited sources → UI
```

---

## Setup

**Requirements:** Python 3.10+, [Ollama](https://ollama.com) installed. No API keys needed.

```bash
# 1. Install Ollama and pull the model (one-time, ~2 GB download)
#    Download from https://ollama.com, then:
ollama pull llama3.2

# 2. Clone and enter the project
git clone <this-repo>
cd danfoss-rag-demo

# 3. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 4. Install dependencies
pip install -r requirements.txt
# Note: sentence-transformers downloads BAAI/bge-small-en-v1.5 (~130 MB) on first use

# 5. Add engineering PDFs
#    Run the included download script to fetch 5 Danfoss manuals automatically:
bash scripts/download_demo_docs.sh
#    Or drop your own PDFs into ./docs/

# 6. Start Ollama (if not already running)
ollama serve &

# 7. (Optional) Pre-build the vector store via CLI
python scripts/ingest_docs.py

# 8. Launch the app
streamlit run app.py
```

The app opens at `http://localhost:8501`. On first run with PDFs present and no vector store, ingestion runs automatically.

---

## How It Works

### 1. Ingestion (one-time)

When you drop PDFs into `/docs` and trigger ingestion, the system:

- **Loads** each PDF page-by-page using LlamaIndex's `SimpleDirectoryReader`, preserving the filename and page number as metadata on every piece of text.
- **Splits** pages into overlapping chunks using `SentenceSplitter` with a 512-token window and 64-token overlap. The overlap ensures that sentences spanning a chunk boundary are captured in at least one chunk — critical for engineering text where a specification sentence may reference a value defined on the previous line.
- **Embeds** each chunk by calling the OpenAI `text-embedding-3-small` model, which maps the chunk to a 1536-dimensional vector representing its semantic content.
- **Persists** the vectors plus the original chunk text and metadata into a local ChromaDB collection. This is written to `./chroma_db/` on disk, so the expensive embedding step only runs once per document set.

### 2. Retrieval

When you ask a question:

- The question is embedded using the same `text-embedding-3-small` model, producing a query vector in the same 1536-dimensional space.
- ChromaDB performs an approximate nearest-neighbour search (cosine similarity) against all stored chunk vectors and returns the top-5 most semantically similar chunks — regardless of which document they came from.
- Each returned chunk carries its original metadata: source filename, page number, and chunk index.

### 3. Generation

The top-5 retrieved chunks are combined into a single context block and injected into a prompt that instructs `gpt-4o-mini` to:
- Answer **only** from the provided context.
- Respond with "I don't have information on that in the loaded documents." if the context is insufficient.
- Never invent specifications, tolerances, or part numbers.

The model returns a concise, technically precise answer. The UI displays the answer and a collapsible Sources expander showing the top-3 retrieved chunks — so every answer is independently verifiable against the original document.

---

## Design Decisions

**Why LlamaIndex?**
LlamaIndex is built specifically for document-over-LLM workflows. It handles the fiddly parts that would otherwise require custom code: PDF page metadata propagation, chunk-to-node conversion, query engine prompt management, and the storage context abstraction that lets you swap vector stores without touching retrieval logic. For a production system over engineering documents, its modular architecture also makes it straightforward to layer in re-ranking, parent-document retrieval, or hybrid search later.

**Why ChromaDB?**
ChromaDB runs in-process with zero external infrastructure — no Docker, no cloud service, no API key. It persists to a local directory, which means the entire vector store is a folder you can copy, version, or back up. For a proof-of-concept that needs to run anywhere, this removes the biggest operational friction point. At scale, the same LlamaIndex `VectorStore` abstraction makes it trivial to swap ChromaDB for Pinecone, Weaviate, or pgvector.

**Why sentence-window chunking (512 / 64)?**
Engineering documents are dense with cross-references: a tolerance specification on page 12 may only make sense in the context of the parameter definition on page 11. A 512-token window captures roughly a full subsection of a technical manual — enough to include a specification and its surrounding context. The 64-token overlap ensures that a concept split across two chunks is fully captured in at least one of them, reducing the risk of truncated answers where a critical value is cut off at a chunk boundary.

**Why gpt-4o-mini?**
The retrieval step does the heavy lifting of finding the right content. By the time the LLM receives the prompt, 80% of the work is done — the model only needs to read the provided context and rephrase it coherently. `gpt-4o-mini` handles this well at a fraction of the cost of GPT-4o. For a demo processing engineering queries, this keeps API costs well under $0.01 per question. For production use cases requiring deeper reasoning across ambiguous multi-document context, the model can be upgraded in `config.py` without touching any other code.

---

## Demo Documents

The following Danfoss technical manuals are publicly available and make excellent demo content. Download them and drop them into `/docs/`:

| Document | Description | Where to find |
|---|---|---|
| VLT® AutomationDrive FC 301/302 Programming Guide | Variable frequency drive parameter reference — dense with technical specs | [literature.danfoss.com](https://literature.danfoss.com) → search "FC 302 Programming Guide" |
| VLT® Micro Drive FC 51 Operating Instructions | Compact VFD manual covering installation, wiring, and commissioning | [literature.danfoss.com](https://literature.danfoss.com) → search "FC 51 Operating Instructions" |
| AK-CC 55 Electronic Expansion Valve Controller User Guide | Refrigeration control system — good for parameter/configuration questions | [literature.danfoss.com](https://literature.danfoss.com) → search "AK-CC 55" |
| VLT® HVAC Drive FC 102 Design Guide | HVAC application drive — covers energy optimisation and control modes | [literature.danfoss.com](https://literature.danfoss.com) → search "FC 102 Design Guide" |
| Danfoss iC7 Series Functional Safety Manual | Safety-rated drive documentation — tests the system on regulatory/standards queries | [literature.danfoss.com](https://literature.danfoss.com) → search "iC7 Functional Safety" |

All Danfoss product documentation is available at **literature.danfoss.com** — use the search bar and filter by "Manual" or "Technical Guide".

---

## Example Demo Questions

These questions are designed to showcase the system's strengths during a live demo:

1. **"What is the default ramp-up time for the FC 302 drive, and where is it configured?"**
   — Tests parameter lookup with page-specific citation.

2. **"What protective functions does the drive activate when motor current exceeds the rated value?"**
   — Tests multi-chunk synthesis across protection and alarm sections.

3. **"Can the FC 102 be configured for constant pressure control in HVAC systems? What parameters are involved?"**
   — Tests application-mode configuration retrieval.

4. **"What are the STO safety requirements for the iC7 series according to the functional safety manual?"**
   — Tests regulatory/standards retrieval where precision is non-negotiable.

5. **"What is the recommended cable cross-section for a 7.5 kW FC 51 installation?"**
   — Tests technical specification lookup; also demonstrates the "I don't have that" response if the relevant manual isn't loaded.

---

## Project Structure

```
danfoss-rag-demo/
├── app.py                   # Streamlit chat UI — entry point
├── requirements.txt
├── .env.example             # Copy to .env and add OPENAI_API_KEY
├── .gitignore
├── rag/
│   ├── __init__.py
│   ├── config.py            # All tunable parameters in one place
│   ├── ingest.py            # PDF → chunks → embeddings → ChromaDB
│   └── retriever.py         # Query → retrieve → generate → return
├── docs/                    # Drop PDFs here (gitignored except .gitkeep)
│   └── .gitkeep
└── scripts/
    └── ingest_docs.py       # CLI ingestion script for pre-building the store
```

---

## Screenshot

*Add a screenshot here after first run:*

```
![App screenshot](screenshot.png)
```

To capture: open the app, load documents, ask a question, expand the Sources panel, and screenshot the full browser window. A screenshot showing a real Danfoss spec being cited in the Sources expander is the most compelling demo artefact.

---

## Cost Estimate

For a typical demo with 5 Danfoss manuals (~2,000 pages total):

| Operation | Estimated cost |
|---|---|
| One-time ingestion (embedding ~10,000 chunks) | ~$0.002 |
| Per query (embedding + gpt-4o-mini generation) | ~$0.001 |
| Full demo session (50 queries) | ~$0.05 |

All figures based on OpenAI public pricing as of mid-2025.
