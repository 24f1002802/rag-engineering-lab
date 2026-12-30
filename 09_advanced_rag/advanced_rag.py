"""
09_advanced_rag: Query transformation techniques using Groq + local CPU embeddings.

Demonstrates:
1. Query Rewriting (sharpen a vague question)
2. Multi-Query Expansion (generate diverse search queries + RRF fusion)
3. HyDE (Hypothetical Document Embeddings — embed a synthetic draft answer)

Run:
    python 09_advanced_rag/advanced_rag.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from dotenv import load_dotenv
from groq import Groq
from langchain_text_splitters import MarkdownHeaderTextSplitter
from sentence_transformers import SentenceTransformer

load_dotenv()

DATA_PATH = Path(__file__).resolve().parent.parent / "datasets" / "sample_rag_notes.md"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.1-8b-instant"


def load_chunks(path: Path) -> List[Dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "h1"), ("##", "section")])
    docs = splitter.split_text(text)
    return [
        {"section": d.metadata.get("section", "General"), "text": d.page_content.strip()}
        for d in docs
        if d.page_content.strip()
    ]


def llm_call(client: Groq, prompt: str) -> str:
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.2,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content.strip()


def search(query_text: str, doc_embs: np.ndarray, embedder: SentenceTransformer, top_k: int = 3) -> List[int]:
    q_emb = embedder.encode([query_text], normalize_embeddings=True)[0]
    scores = doc_embs @ q_emb
    return np.argsort(scores)[::-1][:top_k].tolist()


def rrf_fuse(rankings: List[List[int]], k: int = 60) -> List[int]:
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return [idx for idx, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def main() -> None:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Set GROQ_API_KEY in your .env file or environment variables.")

    query = sys.argv[1] if len(sys.argv) > 1 else "how do i stop my rag bot from making stuff up?"
    client = Groq(api_key=api_key)
    chunks = load_chunks(DATA_PATH)
    texts = [f"{c['section']}\n{c['text']}" for c in chunks]
    embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    doc_embs = embedder.encode(texts, normalize_embeddings=True)

    print(f"Original query: {query}\n")

    # 1. Baseline
    base_hits = search(query, doc_embs, embedder)
    print("Baseline top sections:", [chunks[i]["section"] for i in base_hits])

    # 2. Query Rewriting
    rewritten = llm_call(
        client,
        f"Rewrite this question into a concise, technical search query for a RAG docs database. "
        f"Return only the rewritten query.\n\nQuestion: {query}",
    )
    rewrite_hits = search(rewritten, doc_embs, embedder)
    print(f"\nRewritten query: {rewritten}")
    print("Rewritten top sections:", [chunks[i]["section"] for i in rewrite_hits])

    # 3. Multi-Query Expansion + RRF
    expanded_raw = llm_call(
        client,
        f"Generate 3 diverse search queries to retrieve docs answering this question. "
        f"One query per line, no numbering.\n\nQuestion: {query}",
    )
    sub_queries = [q.strip("- ").strip() for q in expanded_raw.splitlines() if q.strip()][:3]
    rankings = [search(q, doc_embs, embedder) for q in sub_queries]
    fused_hits = rrf_fuse(rankings)[:3]
    print("\nMulti-query expansions:")
    for q in sub_queries:
        print(f"  - {q}")
    print("Multi-query (RRF) top sections:", [chunks[i]["section"] for i in fused_hits])

    # 4. HyDE (Hypothetical Document Embeddings)
    hypo_doc = llm_call(
        client,
        f"Write a short 2-3 sentence textbook-style passage that answers this question.\n\nQuestion: {query}",
    )
    hyde_hits = search(hypo_doc, doc_embs, embedder)
    print(f"\nHyDE passage: {hypo_doc}")
    print("HyDE top sections:", [chunks[i]["section"] for i in hyde_hits])


if __name__ == "__main__":
    main()
