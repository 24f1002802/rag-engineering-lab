"""
08_reranking: Two-stage retrieval — fast bi-encoder followed by cross-encoder reranking.

Run on CPU using lightweight Hugging Face models:
- Stage 1 (Bi-encoder): sentence-transformers/all-MiniLM-L6-v2
- Stage 2 (Cross-encoder): cross-encoder/ms-marco-MiniLM-L-6-v2

Run:
    python 08_reranking/rerank_demo.py
    python 08_reranking/rerank_demo.py "Which metrics check hallucinations in RAG?"
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from langchain_text_splitters import MarkdownHeaderTextSplitter
from sentence_transformers import CrossEncoder, SentenceTransformer

DATA_PATH = Path(__file__).resolve().parent.parent / "datasets" / "sample_rag_notes.md"
BI_ENCODER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_chunks(path: Path) -> List[Dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "h1"), ("##", "section")])
    docs = splitter.split_text(text)
    return [
        {"section": d.metadata.get("section", "General"), "text": d.page_content.strip()}
        for d in docs
        if d.page_content.strip()
    ]


def main() -> None:
    query = sys.argv[1] if len(sys.argv) > 1 else "Which metric checks if claims are supported by context?"
    chunks = load_chunks(DATA_PATH)
    texts = [f"{c['section']}\n{c['text']}" for c in chunks]

    # Stage 1: Fast bi-encoder retrieval
    bi_encoder = SentenceTransformer(BI_ENCODER_MODEL, device="cpu")
    doc_embs = bi_encoder.encode(texts, normalize_embeddings=True)
    q_emb = bi_encoder.encode([query], normalize_embeddings=True)[0]
    bi_scores = doc_embs @ q_emb
    candidate_indices = np.argsort(bi_scores)[::-1][: len(chunks)].tolist()

    print(f"Query: {query}\n")
    print("=== Stage 1: Bi-Encoder Ranking ===")
    for rank, idx in enumerate(candidate_indices, start=1):
        print(f"  {rank}. [bi_score={bi_scores[idx]:.4f}] [{chunks[idx]['section']}]")

    # Stage 2: Cross-encoder reranking
    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, device="cpu")
    pairs = [(query, texts[idx]) for idx in candidate_indices]
    ce_scores = cross_encoder.predict(pairs)
    reranked = sorted(zip(candidate_indices, ce_scores), key=lambda x: x[1], reverse=True)

    print("\n=== Stage 2: Cross-Encoder Reranked ===")
    for rank, (idx, score) in enumerate(reranked, start=1):
        print(f"  {rank}. [ce_score={float(score):.4f}] [{chunks[idx]['section']}]")


if __name__ == "__main__":
    main()
