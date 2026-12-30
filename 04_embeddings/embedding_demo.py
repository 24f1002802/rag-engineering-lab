"""
04_embeddings: Local CPU embedding inspection & cosine similarity matrix.
Uses sentence-transformers/all-MiniLM-L6-v2 (~90 MB, runs fast on CPU).

Run:
    python 04_embeddings/embedding_demo.py
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SENTENCES = [
    "RAG reduces hallucinations by grounding LLM answers in retrieved documents.",
    "Retrieval-augmented generation fetches external context before answering.",
    "BM25 is effective for exact keyword, acronym, and identifier matching.",
    "Cross-encoder rerankers improve top-k retrieval precision.",
    "Baking sourdough bread requires flour, water, salt, and fermentation time.",
]


def main() -> None:
    print(f"Loading embedding model on CPU: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    embeddings = model.encode(SENTENCES, normalize_embeddings=True)

    print(f"Shape: {embeddings.shape} (sentences x dimensions)")
    print(f"First vector norm: {np.linalg.norm(embeddings[0]):.4f}")
    print(f"Sample values [0:5]: {np.round(embeddings[0][:5], 4).tolist()}")

    sim_matrix = embeddings @ embeddings.T
    print("\nPairwise Cosine Similarity Matrix:")
    header = "     " + " ".join(f"  S{i}  " for i in range(len(SENTENCES)))
    print(header)
    for i, row in enumerate(sim_matrix):
        vals = " ".join(f"{val:6.3f}" for val in row)
        print(f"S{i}:  {vals}")

    print("\nLegend:")
    for i, s in enumerate(SENTENCES):
        print(f"  S{i}: {s}")


if __name__ == "__main__":
    main()
