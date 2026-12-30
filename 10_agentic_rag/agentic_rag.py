"""
10_agentic_rag: Minimal agentic RAG loop using LangChain + Groq tool calling.

The agent decides when to call the local knowledge-base search tool (and can
run follow-up searches if the first result isn't enough) before answering.

Run:
    python 10_agentic_rag/agentic_rag.py
    python 10_agentic_rag/agentic_rag.py "What chunk size is recommended and why?"
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_text_splitters import MarkdownHeaderTextSplitter
from sentence_transformers import SentenceTransformer

load_dotenv()

DATA_PATH = Path(__file__).resolve().parent.parent / "datasets" / "sample_rag_notes.md"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.1-8b-instant"


def build_index() -> tuple[List[Dict[str, str]], np.ndarray, SentenceTransformer]:
    text = DATA_PATH.read_text(encoding="utf-8")
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "h1"), ("##", "section")])
    docs = splitter.split_text(text)
    chunks = [
        {"section": d.metadata.get("section", "General"), "text": d.page_content.strip()}
        for d in docs
        if d.page_content.strip()
    ]
    embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    corpus = [f"{c['section']}\n{c['text']}" for c in chunks]
    embeddings = embedder.encode(corpus, normalize_embeddings=True)
    return chunks, embeddings, embedder


def main() -> None:
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("Set GROQ_API_KEY in your .env file or environment variables.")

    question = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "What chunk size should I start with, and how should I evaluate retrieval quality?"
    )
    chunks, embeddings, embedder = build_index()

    @tool
    def search_rag_notes(query: str, top_k: int = 2) -> str:
        """Search the local RAG engineering notes knowledge base."""
        q_emb = embedder.encode([query], normalize_embeddings=True)[0]
        scores = embeddings @ q_emb
        top_idx = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_idx:
            c = chunks[idx]
            results.append(f"[Section: {c['section']} | score={scores[idx]:.3f}]\n{c['text']}")
        return "\n\n---\n\n".join(results)

    @tool
    def list_kb_sections() -> str:
        """List all section titles available in the local RAG knowledge base."""
        return "\n".join(f"- {c['section']}" for c in chunks)

    tools = [search_rag_notes, list_kb_sections]
    tool_map = {t.name: t for t in tools}

    llm = ChatGroq(model=GROQ_MODEL, temperature=0).bind_tools(tools)
    messages = [
        SystemMessage(
            content=(
                "You are a careful RAG assistant. Use your tools to look up facts in the "
                "local knowledge base before answering. Cite section names in your answer. "
                "If information is not in the notes, say you don't know."
            )
        ),
        HumanMessage(content=question),
    ]

    print(f"Question: {question}\n")
    max_steps = 5
    for step in range(1, max_steps + 1):
        response = llm.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            print("=== Final Answer ===")
            print(response.content)
            return

        for call in response.tool_calls:
            print(f"[Step {step}] Tool call: {call['name']}({call['args']})")
            selected = tool_map[call["name"]]
            output = selected.invoke(call["args"])
            messages.append(ToolMessage(content=str(output), tool_call_id=call["id"]))

    print("Reached max reasoning steps without a final answer.")


if __name__ == "__main__":
    main()
