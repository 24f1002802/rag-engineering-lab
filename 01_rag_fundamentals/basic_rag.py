"""
01_rag_fundamentals: Minimal RAG from scratch (no LangChain/LlamaIndex)
Uses local Hugging Face embeddings (CPU) + cosine similarity + Groq LLM.

Run:
    python 01_rag_fundamentals/basic_rag.py
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

DATA_PATH = Path(__file__).resolve().parent.parent / "datasets" / "sample_rag_notes.md"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.1-8b-instant"


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """Simple sliding-window character chunker."""
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def retrieve(
    query: str,
    chunks: List[str],
    chunk_embeddings: np.ndarray,
    embedder: SentenceTransformer,
    top_k: int = 3,
) -> List[Tuple[float, str]]:
    """Cosine similarity search over normalized embeddings."""
    q_emb = embedder.encode([query], normalize_embeddings=True)[0]
    scores = chunk_embeddings @ q_emb  # dot product == cosine similarity when normalized
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), chunks[i]) for i in top_indices]


def generate_answer(query: str, retrieved: List[Tuple[float, str]]) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Set GROQ_API_KEY in your .env file or environment variables.")

    context = "\n\n---\n\n".join(text for _, text in retrieved)
    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question strictly using the context below. "
                    "If the answer is not in the context, say you don't know."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            },
        ],
    )
    return completion.choices[0].message.content


def main() -> None:
    text = DATA_PATH.read_text(encoding="utf-8")
    chunks = chunk_text(text, chunk_size=500, overlap=100)
    print(f"Loaded {DATA_PATH.name} -> {len(chunks)} chunks")

    embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    chunk_embeddings = embedder.encode(chunks, normalize_embeddings=True)

    query = "Why is hybrid search better than pure vector search?"
    top_matches = retrieve(query, chunks, chunk_embeddings, embedder, top_k=3)

    print(f"\nQuery: {query}\n")
    print("Top retrieved chunks:")
    for rank, (score, chunk) in enumerate(top_matches, start=1):
        preview = chunk.replace("\n", " ")[:120]
        print(f"  {rank}. [score={score:.3f}] {preview}...")

    print("\nAnswer:")
    print(generate_answer(query, top_matches))


if __name__ == "__main__":
    main()
