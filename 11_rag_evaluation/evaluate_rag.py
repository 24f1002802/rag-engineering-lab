"""
11_rag_evaluation: Evaluate retrieval (Hit@K, MRR, Context Keyword Recall) and
optionally generation (Faithfulness & Answer Relevancy via Groq LLM-as-a-judge).

Works without an API key for retrieval metrics!
If GROQ_API_KEY is set, it also runs LLM-as-a-judge answer checks.

Run:
    python 11_rag_evaluation/evaluate_rag.py
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
from dotenv import load_dotenv
from langchain_text_splitters import MarkdownHeaderTextSplitter
from sentence_transformers import SentenceTransformer

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "datasets" / "sample_rag_notes.md"
EVAL_PATH = ROOT / "datasets" / "eval_qa.json"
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


def judge_score(client, question: str, context: str, answer: str) -> Dict[str, float]:
    prompt = (
        "Score the RAG answer on two metrics from 0.0 to 1.0:\n"
        "- faithfulness: Are all claims supported strictly by the context?\n"
        "- answer_relevancy: Does the answer directly address the question?\n\n"
        'Return ONLY valid JSON like: {"faithfulness": 1.0, "answer_relevancy": 0.9}\n\n'
        f"Question: {question}\nContext: {context}\nAnswer: {answer}"
    )
    raw = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    ).choices[0].message.content.strip()
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return {"faithfulness": 0.0, "answer_relevancy": 0.0}
    data = json.loads(match.group(0))
    return {
        "faithfulness": float(data.get("faithfulness", 0.0)),
        "answer_relevancy": float(data.get("answer_relevancy", 0.0)),
    }


def main() -> None:
    chunks = load_chunks(DATA_PATH)
    qa_items = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    top_k = 3

    embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    corpus = [f"{c['section']}\n{c['text']}" for c in chunks]
    doc_embs = embedder.encode(corpus, normalize_embeddings=True)

    api_key = os.getenv("GROQ_API_KEY")
    client = None
    if api_key and "your_groq_api_key" not in api_key:
        from groq import Groq

        client = Groq(api_key=api_key)

    hits = 0
    mrr_total = 0.0
    recall_total = 0.0
    faith_scores: List[float] = []
    rel_scores: List[float] = []

    print(f"Evaluating {len(qa_items)} questions (top_k={top_k})\n")
    for idx, item in enumerate(qa_items, start=1):
        question = item["question"]
        expected_section = item["expected_section"]
        keywords = [kw.lower() for kw in item["expected_keywords"]]

        q_emb = embedder.encode([question], normalize_embeddings=True)[0]
        scores = doc_embs @ q_emb
        top_indices = np.argsort(scores)[::-1][:top_k].tolist()
        retrieved_sections = [chunks[i]["section"] for i in top_indices]
        combined_context = "\n\n".join(chunks[i]["text"] for i in top_indices)

        # Retrieval metrics
        hit = expected_section in retrieved_sections
        hits += int(hit)
        rr = 1.0 / (retrieved_sections.index(expected_section) + 1) if hit else 0.0
        mrr_total += rr
        found_kw = sum(1 for kw in keywords if kw in combined_context.lower())
        kw_recall = found_kw / len(keywords) if keywords else 1.0
        recall_total += kw_recall

        status = "HIT " if hit else "MISS"
        print(f"[{idx}] {status} | RR={rr:.2f} | KwRecall={kw_recall:.2f} | Q: {question}")

        if client is not None:
            answer = client.chat.completions.create(
                model=GROQ_MODEL,
                temperature=0,
                messages=[
                    {
                        "role": "system",
                        "content": "Answer strictly using the context. Say you don't know if missing.",
                    },
                    {"role": "user", "content": f"Context:\n{combined_context}\n\nQuestion: {question}"},
                ],
            ).choices[0].message.content.strip()
            judged = judge_score(client, question, combined_context, answer)
            faith_scores.append(judged["faithfulness"])
            rel_scores.append(judged["answer_relevancy"])
            print(
                f"     Faithfulness={judged['faithfulness']:.2f} | "
                f"AnswerRelevancy={judged['answer_relevancy']:.2f}"
            )

    n = len(qa_items)
    print("\n=== Summary Metrics ===")
    print(f"Hit@{top_k}:              {hits / n:.2f} ({hits}/{n})")
    print(f"MRR@{top_k}:              {mrr_total / n:.2f}")
    print(f"Avg Keyword Recall: {recall_total / n:.2f}")

    if faith_scores:
        print(f"Avg Faithfulness:   {sum(faith_scores) / len(faith_scores):.2f}")
        print(f"Avg Relevancy:      {sum(rel_scores) / len(rel_scores):.2f}")
    else:
        print("\n(Set GROQ_API_KEY in .env to also run LLM-as-a-judge Faithfulness & Relevancy.)")


if __name__ == "__main__":
    main()
