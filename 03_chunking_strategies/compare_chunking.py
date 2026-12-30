"""
03_chunking_strategies: Compare common text splitting strategies on the same document.

Strategies compared:
1. Fixed-size character chunking
2. Recursive character splitting (recommended default)
3. Markdown header-based splitting
4. Simple sentence-grouped semantic-friendly splitting

Run:
    python 03_chunking_strategies/compare_chunking.py
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List

from langchain_text_splitters import (
    CharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "datasets" / "sample_rag_notes.md"


def sentence_chunk(text: str, max_chars: int = 450, overlap_sentences: int = 1) -> List[str]:
    """Group sentences up to max_chars while preserving sentence boundaries."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n{2,}", text) if s.strip()]
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for sent in sentences:
        if current and current_len + len(sent) + 1 > max_chars:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences > 0 else []
            current_len = sum(len(s) for s in current)
        current.append(sent)
        current_len += len(sent) + 1

    if current:
        chunks.append(" ".join(current))
    return chunks


def summarize(name: str, chunks: List[str]) -> None:
    lengths = [len(c) for c in chunks]
    avg_len = sum(lengths) / len(lengths) if lengths else 0
    print(f"\n=== {name} ===")
    print(f"Chunks: {len(chunks)} | Min: {min(lengths)} | Max: {max(lengths)} | Avg: {avg_len:.1f} chars")
    for i, chunk in enumerate(chunks[:3], start=1):
        preview = chunk.replace("\n", " ")[:110]
        print(f"  [{i}] ({len(chunk)} chars) {preview}...")


def main() -> None:
    text = DATA_PATH.read_text(encoding="utf-8")
    print(f"Document: {DATA_PATH.name} ({len(text)} chars)")

    fixed = CharacterTextSplitter(separator="", chunk_size=400, chunk_overlap=80).split_text(text)
    summarize("1. Fixed-Size Character", fixed)

    recursive = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=80,
        separators=["\n## ", "\n\n", "\n", ". ", " ", ""],
    ).split_text(text)
    summarize("2. Recursive Character (Default)", recursive)

    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "H1"), ("##", "H2")])
    md_docs = md_splitter.split_text(text)
    md_chunks = [f"{doc.metadata.get('H2', doc.metadata.get('H1', 'Section'))}: {doc.page_content}" for doc in md_docs]
    summarize("3. Markdown Header Splitter", md_chunks)

    sent_chunks = sentence_chunk(text, max_chars=400, overlap_sentences=1)
    summarize("4. Sentence-Boundary Grouping", sent_chunks)


if __name__ == "__main__":
    main()
