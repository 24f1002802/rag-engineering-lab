# LangChain Multi-Document RAG Chat

Chat with your **PDF, DOCX, TXT, MD, CSV, XLSX, PPTX, and JSON** files on a normal CPU laptop (no GPU needed).

- **Framework:** LangChain
- **Embeddings:** Hugging Face `sentence-transformers/all-MiniLM-L6-v2` (runs locally on CPU)
- **Vector Store:** ChromaDB (in-memory per session)
- **LLM:** Groq (`llama-3.1-8b-instant` or `llama-3.3-70b-versatile`)
- **UI:** Streamlit

## Setup (Windows PowerShell)

1. Open this folder in PowerShell:
   ```powershell
   cd C:\Users\mypc\.gemini\antigravity\scratch\langchain-doc-chat
   ```

2. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

4. Add your free Groq API key (from [console.groq.com](https://console.groq.com)):
   - Copy `.env.example` to `.env` and paste your key into `GROQ_API_KEY=...`
   - Or paste it directly into the sidebar when the app opens.

5. Run the app:
   ```powershell
   streamlit run app.py
   ```

## Note on Legacy `.doc` Files
Modern `.docx` files work out of the box via `docx2txt`. Legacy binary `.doc` files are caught cleanly and will prompt you to save/export them as `.docx` or `.pdf`.
