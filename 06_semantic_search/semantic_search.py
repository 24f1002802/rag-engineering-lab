"""
06_semantic_search: Section-aware semantic search with score thresholding and metadata filtering.

Run:
    python 06_semantic_search/semantic_search.py
    python 06_semantic_search/semantic_search.py "What is RRF?"
    python 06_semantic_search/semantic_search.py "context recall" --section "Evaluation with RAGAS"
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from langchain_text_splitters import MarkdownHeaderTextSplitter
from sentence_transformers import SentenceTransformer

DATA_PATH = Path(__file__).resolve().parent.parent / "datasets" / "sample_rag_notes.md"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_sections(path: Path) -> List[Dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "h1"), ("##", "section")])
    docs = splitter.split_text(text)
    return [
        {
            "section": doc.metadata.get("section", "General"),
            "text": doc.page_content.strip(),
        }
        for doc in docs
        if doc.page_content.strip()
    ]


def semantic_search(
    query: str,
    records: List[Dict[str, str]],
    embeddings: np.ndarray,
    model: SentenceTransformer,
    top_k: int = 3,
    min_score: float = 0.15,
    section_filter: Optional[str] = None,
) -> List[Tuple[float, Dict[str, str]]]:
    q_emb = model.encode([query], normalize_embeddings=True)[0]
    scores = embeddings @ q_emb

    matches: List[Tuple[float, Dict[str, str]]] = []
    for score, rec in zip(scores, records):
        if section_filter and section_filter.lower() not in rec["section"].lower():
            continue
        if float(score) >= min_score:
            matches.append((float(score), rec))

    matches.sort(key=lambda item: item[0], reverse=True)
    return matches[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic search with metadata filtering.")
    parser.add_argument("query", nargs="?", default="What are good chunk size defaults?")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=0.15)
    parser.add_argument("--section", type=str, default=None, help="Filter by section substring")
    args = parser.parse_args()

    records = load_sections(DATA_PATH)
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    corpus = [f"{r['section']}\n{r['text']}" for r in records]
    embeddings = model.encode(corpus, normalize_embeddings=True)

    results = semantic_search(
        query=args.query,
        records=records,
        embeddings=embeddings,
        model=model,
        top_k=args.top_k,
        min_score=args.min_score,
        section_filter=args.section,
    )

    print(f"Query: {args.query}")
    if args.section:
        print(f"Section filter: {args.section}")
    print(f"Matches (min_score={args.min_score}): {len(results)}\n")
    for rank, (score, rec) in enumerate(results, start=1):
        preview = rec["text"].replace("\n", " ")[:150]
        print(f"{rank}. [score={score:.3f}] [{rec['section']}] {preview}...")


if __name__ == "__main__":
    main()
