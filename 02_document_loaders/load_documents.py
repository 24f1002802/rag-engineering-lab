"""
02_document_loaders: Multi-format document loader demo.
Loads supported files from a directory and prints metadata and previews.

Supported formats: .md, .txt, .pdf, .docx, .csv, .json, .pptx, .xlsx, .xls

Run:
    python 02_document_loaders/load_documents.py
    python 02_document_loaders/load_documents.py datasets
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

from langchain_core.documents import Document

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "datasets"
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".docx", ".csv", ".json", ".pptx", ".xlsx", ".xls"}


def load_file(path: Path) -> List[Document]:
    """Load a single file into a list of LangChain Documents."""
    ext = path.suffix.lower()

    if ext in {".md", ".txt"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        return [Document(page_content=text, metadata={"source": path.name, "type": ext})]

    if ext == ".json":
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        text = json.dumps(data, indent=2, ensure_ascii=False)
        return [Document(page_content=text, metadata={"source": path.name, "type": ext})]

    if ext == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader

        return PyPDFLoader(str(path)).load()

    if ext == ".docx":
        from langchain_community.document_loaders import Docx2txtLoader

        return Docx2txtLoader(str(path)).load()

    if ext == ".csv":
        from langchain_community.document_loaders import CSVLoader

        return CSVLoader(str(path), encoding="utf-8").load()

    if ext == ".pptx":
        from pptx import Presentation

        prs = Presentation(str(path))
        docs: List[Document] = []
        for idx, slide in enumerate(prs.slides, start=1):
            parts = [
                shape.text.strip()
                for shape in slide.shapes
                if hasattr(shape, "text") and shape.text and shape.text.strip()
            ]
            if parts:
                docs.append(
                    Document(
                        page_content="\n".join(parts),
                        metadata={"source": path.name, "slide": idx, "type": ext},
                    )
                )
        return docs

    if ext in {".xlsx", ".xls"}:
        import pandas as pd

        sheets = pd.read_excel(path, sheet_name=None)
        docs = []
        for sheet_name, df in sheets.items():
            docs.append(
                Document(
                    page_content=df.to_csv(index=False),
                    metadata={"source": path.name, "sheet": str(sheet_name), "type": ext},
                )
            )
        return docs

    raise ValueError(f"Unsupported file type: {ext}")


def load_directory(directory: Path) -> List[Document]:
    """Load all supported files in a directory (non-recursive)."""
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    all_docs: List[Document] = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            loaded = load_file(path)
            all_docs.extend(loaded)
            print(f"Loaded {path.name}: {len(loaded)} document(s)")
    return all_docs


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    docs = load_directory(target)

    print(f"\nTotal documents loaded: {len(docs)}")
    for idx, doc in enumerate(docs, start=1):
        preview = doc.page_content.replace("\n", " ")[:140]
        print(f"\n[{idx}] metadata={doc.metadata}")
        print(f"    chars={len(doc.page_content)} | preview: {preview}...")


if __name__ == "__main__":
    main()
