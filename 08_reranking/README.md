# 08 - Reranking (Cross-Encoder)

Demonstrates two-stage retrieval on CPU:
1. **Bi-encoder** (`all-MiniLM-L6-v2`) quickly retrieves candidate chunks.
2. **Cross-encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) jointly scores each `(query, chunk)` pair for higher top-k precision.

## Run

```powershell
python 08_reranking/rerank_demo.py
python 08_reranking/rerank_demo.py "Which metrics check hallucinations in RAG?"
```
