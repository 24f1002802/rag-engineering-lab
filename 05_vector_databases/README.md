# 05 - Vector Databases (ChromaDB vs FAISS)

Index the same document chunks into both **ChromaDB** and **FAISS (CPU)**, save them locally, reload them, and compare top-k retrieval results.

## When to Pick Which
- **ChromaDB**: Great default for prototypes and local RAG apps with rich metadata filtering.
- **FAISS**: Ultra-fast local similarity search for large static vector collections.

## Run

```powershell
python 05_vector_databases/chroma_vs_faiss.py
```
