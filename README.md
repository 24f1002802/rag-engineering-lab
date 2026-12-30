# RAG Engineering Lab

A progressive, hands-on **Retrieval-Augmented Generation (RAG)** repository designed to run smoothly on a **CPU laptop (no GPU required)** using:
- **Embeddings & Reranking:** Local Hugging Face (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`)
- **Vector Stores:** Local ChromaDB & FAISS (`faiss-cpu`)
- **LLM:** Groq free tier (`llama-3.1-8b-instant`)
- **UI:** Streamlit multi-document chat app (`applications/langchain-doc-chat`)

## Module Roadmap

| Module | Script | Description |
| --- | --- | --- |
| `01_rag_fundamentals` | `basic_rag.py` | Minimal RAG from scratch (numpy cosine similarity + Groq) |
| `02_document_loaders` | `load_documents.py` | Load `.md`, `.txt`, `.json`, `.pdf`, `.docx`, `.csv`, `.pptx`, `.xlsx` |
| `03_chunking_strategies` | `compare_chunking.py` | Compare fixed, recursive, markdown header, and sentence chunking |
| `04_embeddings` | `embedding_demo.py` | CPU embedding inspection & pairwise cosine similarity matrix |
| `05_vector_databases` | `chroma_vs_faiss.py` | Side-by-side local persistence & search: ChromaDB vs FAISS |
| `06_semantic_search` | `semantic_search.py` | Score-thresholded & section-filtered semantic search |
| `07_hybrid_search` | `hybrid_search.py` | Dense vector + BM25 keyword search fused with RRF |
| `08_reranking` | `rerank_demo.py` | Two-stage bi-encoder + cross-encoder reranking |
| `09_advanced_rag` | `advanced_rag.py` | Query rewriting, multi-query expansion (RRF), and HyDE |
| `10_agentic_rag` | `agentic_rag.py` | Tool-calling LangChain + Groq agentic RAG loop |
| `11_rag_evaluation` | `evaluate_rag.py` | `Hit@K`, `MRR@K`, keyword recall, and LLM-as-a-judge metrics |
| `12_mcp_integration` | `rag_mcp_server.py` | FastMCP stdio server exposing your local RAG retriever |

## Extra Folders

- `applications/langchain-doc-chat/` — Streamlit chat app for PDF, DOCX, TXT, MD, CSV, XLSX, PPTX, and JSON
- `datasets/` — Shared `sample_rag_notes.md` and `eval_qa.json`
- `notebooks/` — Interactive `01_rag_playground.ipynb`

## Quick Start (Windows PowerShell)

```powershell
cd C:\Users\mypc\rag-engineering-lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Paste your free Groq API key (from https://console.groq.com) into .env
```

Run any module:

```powershell
python 01_rag_fundamentals\basic_rag.py
python 02_document_loaders\load_documents.py
python 03_chunking_strategies\compare_chunking.py
python 04_embeddings\embedding_demo.py
python 05_vector_databases\chroma_vs_faiss.py
python 06_semantic_search\semantic_search.py
python 07_hybrid_search\hybrid_search.py
python 08_reranking\rerank_demo.py
python 09_advanced_rag\advanced_rag.py
python 10_agentic_rag\agentic_rag.py
python 11_rag_evaluation\evaluate_rag.py
```

Run the Streamlit app:

```powershell
cd applications\langchain-doc-chat
streamlit run app.py
```

Run the MCP server (for Antigravity / Claude Desktop / Cursor):

```powershell
python 12_mcp_integration\rag_mcp_server.py
```
