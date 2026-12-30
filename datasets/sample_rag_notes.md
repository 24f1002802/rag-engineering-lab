# Sample Knowledge Base: RAG Engineering Notes

## What is Retrieval-Augmented Generation (RAG)?
Retrieval-Augmented Generation (RAG) combines a retrieval system with a large language model (LLM). Instead of relying solely on parametric knowledge memorized during training, RAG fetches relevant passages from an external knowledge base at query time and injects them into the prompt. This reduces hallucinations, keeps answers up to date, and allows citing exact source documents.

## Core RAG Pipeline
A standard RAG pipeline has two stages:
1. Indexing (offline): Documents are loaded, cleaned, split into overlapping chunks, embedded into dense vectors, and stored in a vector database.
2. Querying (online): A user query is embedded into the same vector space, the top-k most similar chunks are retrieved, and the LLM generates an answer grounded strictly in those retrieved chunks.

## Chunking Guidelines
Good starting defaults for recursive character splitting are a chunk size of 500 to 1000 characters with 100 to 150 characters of overlap. Too small chunks lose context; too large chunks add noise and dilute vector similarity scores.

## Hybrid Search and Reranking
Pure vector search excels at semantic similarity, while BM25 excels at exact keyword, acronym, and ID matching. Hybrid search combines both using Reciprocal Rank Fusion (RRF). Adding a cross-encoder reranker on top of the initial 15 to 20 candidates typically boosts top-3 precision significantly.

## Evaluation with RAGAS
Key RAG evaluation metrics include:
- Faithfulness: Are all claims in the answer supported by the retrieved context?
- Answer Relevancy: Does the answer directly address the user's question?
- Context Precision: Are the most relevant chunks ranked at the top?
- Context Recall: Did retrieval capture all information needed to answer the question?
