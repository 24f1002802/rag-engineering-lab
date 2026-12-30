from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pandas as pd
from langchain_community.document_loaders import CSVLoader, Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = [
    "pdf",
    "docx",
    "doc",
    "txt",
    "md",
    "csv",
    "xlsx",
    "xls",
    "pptx",
    "json",
]


def _load_pptx(file_path: Path, display_name: str) -> List[Document]:
    from pptx import Presentation

    prs = Presentation(str(file_path))
    docs: List[Document] = []
    for slide_idx, slide in enumerate(prs.slides, start=1):
        texts: List[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    texts.append(text)
            if shape.has_table:
                for row in shape.table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        texts.append(row_text)
        if texts:
            docs.append(
                Document(
                    page_content="\n".join(texts),
                    metadata={"source": display_name, "page": slide_idx},
                )
            )
    return docs


def _load_excel(file_path: Path, display_name: str) -> List[Document]:
    sheets = pd.read_excel(file_path, sheet_name=None)
    docs: List[Document] = []
    for sheet_name, df in sheets.items():
        if df.empty:
            continue
        content = df.fillna("").to_string(index=False)
        docs.append(
            Document(
                page_content=f"Sheet: {sheet_name}\n{content}",
                metadata={"source": display_name, "sheet": str(sheet_name)},
            )
        )
    return docs


def _load_json(file_path: Path, display_name: str) -> List[Document]:
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    try:
        parsed = json.loads(raw)
        formatted = json.dumps(parsed, indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        formatted = raw
    return [Document(page_content=formatted, metadata={"source": display_name})]


def load_document(file_path: str | Path, display_name: str | None = None) -> List[Document]:
    """Load a single document into a list of LangChain Document objects."""
    path = Path(file_path)
    name = display_name or path.name
    ext = path.suffix.lower().lstrip(".")

    if ext == "pdf":
        docs = PyPDFLoader(str(path)).load()
        for doc in docs:
            doc.metadata["source"] = name
            # Make page number 1-based for display
            if "page" in doc.metadata and isinstance(doc.metadata["page"], int):
                doc.metadata["page"] += 1
        return docs

    if ext == "docx":
        docs = Docx2txtLoader(str(path)).load()
        for doc in docs:
            doc.metadata["source"] = name
        return docs

    if ext == "doc":
        try:
            docs = Docx2txtLoader(str(path)).load()
            for doc in docs:
                doc.metadata["source"] = name
            return docs
        except Exception as exc:
            raise ValueError(
                f"'{name}' uses the legacy binary .doc format. "
                "Please save/export it as .docx or .pdf and upload again."
            ) from exc

    if ext in {"txt", "md"}:
        docs = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True).load()
        for doc in docs:
            doc.metadata["source"] = name
        return docs

    if ext == "csv":
        docs = CSVLoader(str(path), encoding="utf-8").load()
        for doc in docs:
            doc.metadata["source"] = name
        return docs

    if ext in {"xlsx", "xls"}:
        return _load_excel(path, name)

    if ext == "pptx":
        return _load_pptx(path, name)

    if ext == "json":
        return _load_json(path, name)

    raise ValueError(
        f"Unsupported file type '.{ext}'. Supported types: {', '.join(SUPPORTED_EXTENSIONS)}"
    )
