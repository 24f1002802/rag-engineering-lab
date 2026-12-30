# 11 - RAG Evaluation

Evaluates your RAG pipeline against `datasets/eval_qa.json`:
- **Retrieval metrics (no API key needed)**:
  - `Hit@K`: Did the expected section appear in the top `K` chunks?
  - `MRR@K` (Mean Reciprocal Rank): Was the right section ranked first?
  - `Keyword Recall`: Were the expected key facts present in the retrieved context?
- **Generation metrics (with `GROQ_API_KEY`)**:
  - `Faithfulness`: Are all claims supported strictly by the retrieved context?
  - `Answer Relevancy`: Does the answer directly address the question?

## Run

```powershell
python 11_rag_evaluation/evaluate_rag.py
```

Later, you can swap in the `ragas` library to run full RAGAS evaluations on larger datasets.
