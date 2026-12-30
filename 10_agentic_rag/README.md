# 10 - Agentic RAG

Implements a lightweight tool-calling RAG agent with **LangChain + Groq**:
- Exposes `search_rag_notes(query, top_k)` and `list_kb_sections()` as tools.
- Runs an iterative reasoning loop where the LLM decides *when* to search, *what* to search for, and *how many* lookups are needed before answering with section citations.

## Run

Requires `GROQ_API_KEY` in `.env`.

```powershell
python 10_agentic_rag/agentic_rag.py
python 10_agentic_rag/agentic_rag.py "Compare hybrid search and RAGAS metrics."
```
