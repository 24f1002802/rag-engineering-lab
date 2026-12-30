"""
12_mcp_integration: Expose your local RAG knowledge base as an MCP server (stdio).

Tools exposed:
- search_knowledge_base(query, top_k=3): Semantic search over datasets/*.md and *.txt
- list_documents(): List indexed files in datasets/

Install MCP SDK (optional dependency):
    pip install mcp

Run directly (stdio transport, meant to be launched by an MCP client):
    python 12_mcp_integration/rag_mcp_server.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
from mcp.server.fastmcp import FastMCP
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).resolve().parent.parent / "datasets"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

mcp = FastMCP("rag-engineering-lab")

_embedder: SentenceTransformer | None = None
_chunks: List[Dict[str, str]] = []
_embeddings: np.ndarray | None = None


def _ensure_index() -> None:
    global _embedder, _chunks, _embeddings
    if _embeddings is not None:
        return

    _chunks = []
    for path in sorted(DATA_DIR.glob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for idx in range(0, len(text), 420):
            piece = text[idx : idx + 500].strip()
            if piece:
                _chunks.append({"source": path.name, "text": piece})

    _embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    _embeddings = _embedder.encode(
        [c["text"] for c in _chunks],
        normalize_embeddings=True,
    )


@mcp.tool()
def list_documents() -> List[str]:
    """List text and markdown documents available in the local datasets directory."""
    return sorted(
        path.name for path in DATA_DIR.glob("*") if path.is_file() and path.suffix.lower() in {".md", ".txt"}
    )


@mcp.tool()
def search_knowledge_base(query: str, top_k: int = 3) -> str:
    """Semantically search the local RAG engineering knowledge base."""
    _ensure_index()
    assert _embedder is not None and _embeddings is not None

    if not _chunks:
        return "No documents found in datasets/."

    q_emb = _embedder.encode([query], normalize_embeddings=True)[0]
    scores = _embeddings @ q_emb
    top_indices = np.argsort(scores)[::-1][: max(1, min(top_k, len(_chunks)))]

    results = []
    for rank, idx in enumerate(top_indices, start=1):
        chunk = _chunks[idx]
        results.append(
            f"{rank}. [source={chunk['source']} | score={float(scores[idx]):.3f}]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(results)


if __name__ == "__main__":
    mcp.run()
