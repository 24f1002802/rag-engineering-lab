# 09 - Advanced RAG (Query Transformations)

Improves retrieval quality for vague or conversational user questions using **Groq** (`llama-3.1-8b-instant`) + local CPU embeddings:
1. **Query Rewriting** — turns casual phrasing into a focused search query.
2. **Multi-Query Expansion + RRF** — searches with multiple phrasings and fuses results.
3. **HyDE (Hypothetical Document Embeddings)** — embeds a synthetic draft answer to match document style.

## Run

Requires `GROQ_API_KEY` in `.env`.

```powershell
python 09_advanced_rag/advanced_rag.py
python 09_advanced_rag/advanced_rag.py "how do I make chunking better?"
```
