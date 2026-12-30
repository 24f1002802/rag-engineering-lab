"""
05_vector_databases: Side-by-side comparison of local ChromaDB vs FAISS (CPU).

Indexes the same chunks into both stores, persists them under ./_stores/,
and compares top-k search results for the same query.

Run:
    python 05_vector_databases/chroma_vs_faiss.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "datasets" / "sample_rag_notes.md"
STORE_DIR = Path(__file__).resolve().parent / "_stores"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_chunks() -> list[Document]:
    text = DATA_PATH.read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=80)
    return splitter.create_documents(
        texts=[text],
        metadatas=[{"source": DATA_PATH.name}],
    )


def main() -> None:
    chunks = load_chunks()
    query = "How do you evaluate a RAG pipeline?"
    top_k = 3

    print(f"Prepared {len(chunks)} chunks from {DATA_PATH.name}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    if STORE_DIR.exists():
        shutil.rmtree(STORE_DIR)
    chroma_dir = STORE_DIR / "chroma"
    faiss_dir = STORE_DIR / "faiss"

    # 1. ChromaDB (metadata filtering + easy persistence)
    chroma_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(chroma_dir),
    )
    chroma_results = chroma_store.similarity_search_with_score(query, k=top_k)

    # 2. FAISS (fast in-memory/local ANN index)
    faiss_store = FAISS.from_documents(documents=chunks, embedding=embeddings)
    faiss_store.save_local(str(faiss_dir))
    faiss_loaded = FAISS.load_local(
        str(faiss_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    faiss_results = faiss_loaded.similarity_search_with_score(query, k=top_k)

    print(f"\nQuery: {query}\n")
    print("--- ChromaDB (lower L2 distance = closer) ---")
    for rank, (doc, score) in enumerate(chroma_results, start=1):
        preview = doc.page_content.replace("\n", " ")[:110]
        print(f"  {rank}. [distance={score:.4f}] {preview}...")

    print("\n--- FAISS (lower L2 distance = closer) ---")
    for rank, (doc, score) in enumerate(faiss_results, start=1):
        preview = doc.page_content.replace("\n", " ")[:110]
        print(f"  {rank}. [distance={score:.4f}] {preview}...")

    print(f"\nPersisted local indexes to: {STORE_DIR}")


if __name__ == "__main__":
    main()
