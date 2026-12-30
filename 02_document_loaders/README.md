# 02 - Document Loaders

Load multiple document formats (`.md`, `.txt`, `.json`, `.pdf`, `.docx`, `.csv`, `.pptx`, `.xlsx`, `.xls`) into unified LangChain `Document` objects with source metadata.

## Run

```powershell
python 02_document_loaders/load_documents.py
python 02_document_loaders/load_documents.py path/to/your/docs
```

## Key Concept
Every loader normalizes raw files into:
- `page_content`: extracted plain text
- `metadata`: filename, page/slide/sheet number, and file type for citations
