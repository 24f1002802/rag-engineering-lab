# 03 - Chunking Strategies

Compare how different splitting methods affect chunk count, size distribution, and readability on `datasets/sample_rag_notes.md`:

1. **Fixed-size character splitting** — simple sliding window (can cut mid-word/sentence).
2. **Recursive character splitting** — best general-purpose default (`500–1000` chars, `100–150` overlap).
3. **Markdown header splitting** — preserves document sections and metadata.
4. **Sentence-boundary grouping** — avoids breaking sentences in half.

## Run

```powershell
python 03_chunking_strategies/compare_chunking.py
```
