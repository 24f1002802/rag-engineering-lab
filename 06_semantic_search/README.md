# 06 - Semantic Search

Section-aware semantic search over `datasets/sample_rag_notes.md` with:
- Cosine similarity over normalized CPU embeddings
- Minimum score thresholding to filter irrelevant results
- Optional `--section` metadata filtering

## Run

```powershell
python 06_semantic_search/semantic_search.py
python 06_semantic_search/semantic_search.py "What is RRF?"
python 06_semantic_search/semantic_search.py "context recall" --section "Evaluation"
```
