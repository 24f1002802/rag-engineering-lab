# 07 - Hybrid Search (Vector + BM25 + RRF)

Combines dense semantic retrieval (`all-MiniLM-L6-v2`) with sparse keyword matching (`BM25Okapi`) using **Reciprocal Rank Fusion (RRF)**:

`RRF_score(doc) = sum(1 / (k + rank_i(doc)))`

## Run

```powershell
python 07_hybrid_search/hybrid_search.py
python 07_hybrid_search/hybrid_search.py "RRF BM25 keyword matching"
```
