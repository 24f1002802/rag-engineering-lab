"""
07_hybrid_search: Combine dense vector search + sparse BM25 using Reciprocal Rank Fusion (RRF).

Run:
    python 07_hybrid_search/hybrid_search.py
    python 07_hybrid_search/hybrid_search.py "RRF BM25 keyword matching"
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from langchain_text_splitters import MarkdownHeaderTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DATA_PATH = Path(__file__).resolve().parent.parent / "datasets" / "sample_rag_notes.md"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def load_chunks(path: Path) -> List[Dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "h1"), ("##", "section")])
    docs = splitter.split_text(text)
    return [
        {"section": d.metadata.get("section", "General"), "text": d.page_content.strip()}
        for d in docs
        if d.page_content.strip()
    ]


def reciprocal_rank_fusion(rankings: List[List[int]], k: int = 60) -> List[Tuple[int, float]]:
    """Fuse multiple ranked lists of document indices using RRF."""
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_idx in enumerate(ranking, start=1):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def print_ranking(title: str, indices_scores: List[Tuple[int, float]], chunks: List[Dict[str, str]]) -> None:
    print(f"\n=== {title} ===")
    for rank, (idx, score) in enumerate(indices_scores[:3], start=1):
        print(f"  {rank}. [score={score:.4f}] [{chunks[idx]['section']}]")


def main() -> None:
    query = sys.argv[1] if len(sys.argv) > 1 else "How does RRF combine BM25 and semantic search?"
    chunks = load_chunks(DATA_PATH)
    texts = [f"{c['section']}\n{c['text']}" for c in chunks]

    # Dense vector ranking
    embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    doc_embs = embedder.encode(texts, normalize_embeddings=True)
    q_emb = embedder.encode([query], normalize_embeddings=True)[0]
    dense_scores = doc_embs @ q_emb
    dense_order = np.argsort(dense_scores)[::-1].tolist()

    # Sparse BM25 ranking
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_order = np.argsort(bm25_scores)[::-1].tolist()

    # Hybrid RRF ranking
    hybrid_results = reciprocal_rank_fusion([dense_order, bm25_order], k=60)

    print(f"Query: {query}")
    print_ranking("Vector Search Only", [(i, float(dense_scores[i])) for i in dense_order], chunks)
    print_ranking("BM25 Keyword Only", [(i, float(bm25_scores[i])) for i in bm25_order], chunks)
    print_ranking("Hybrid Search (RRF)", hybrid_results, chunks)


if __name__ == "__main__":
    main()
