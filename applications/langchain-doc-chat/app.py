from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Dict, List

import streamlit as st
from dotenv import load_dotenv

from loaders import SUPPORTED_EXTENSIONS, load_document
from rag_engine import (
    DEFAULT_EMBEDDING_MODEL,
    GROQ_MODELS,
    answer_question,
    build_vectorstore,
    load_embeddings,
)

load_dotenv()

st.set_page_config(
    page_title="Chat with Your Documents",
    page_icon="📄",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading local embedding model (first run downloads ~90 MB)...")
def get_embeddings():
    return load_embeddings(DEFAULT_EMBEDDING_MODEL)


def init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("vectorstore", None)
    st.session_state.setdefault("indexed_files", [])
    st.session_state.setdefault("chunk_count", 0)


def format_source_label(metadata: Dict) -> str:
    source = metadata.get("source", "Unknown file")
    details: List[str] = []
    if "page" in metadata:
        details.append(f"Page {metadata['page']}")
    if "sheet" in metadata:
        details.append(f"Sheet {metadata['sheet']}")
    if "row" in metadata:
        details.append(f"Row {metadata['row']}")
    return f"{source} — {', '.join(details)}" if details else source


init_state()

st.title("📄 Chat with Your Documents")
st.caption("LangChain + Local Hugging Face Embeddings (CPU) + Groq LLM")

def get_default_api_key() -> str:
    env_key = os.getenv("GROQ_API_KEY", "")
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GROQ_API_KEY", ""))
    except Exception:
        return ""


with st.sidebar:
    st.header("1. API & Model Settings")
    default_key = get_default_api_key()
    groq_api_key = st.text_input(
        "Groq API Key",
        value=default_key,
        type="password",
        help="Get a free API key at https://console.groq.com",
    )
    model_name = st.selectbox("Groq Model", options=GROQ_MODELS, index=0)

    with st.expander("Advanced RAG Settings"):
        chunk_size = st.slider("Chunk size", 300, 2000, 1000, step=100)
        chunk_overlap = st.slider("Chunk overlap", 0, 400, 150, step=25)
        top_k = st.slider("Chunks to retrieve (k)", 1, 10, 4)

    st.divider()
    st.header("2. Upload Documents")
    uploaded_files = st.file_uploader(
        "PDF, DOCX, DOC, TXT, MD, CSV, XLSX, PPTX, JSON",
        type=SUPPORTED_EXTENSIONS,
        accept_multiple_files=True,
    )

    if st.button("Process Documents", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one file first.")
        else:
            all_docs = []
            errors = []
            processed_names = []

            with st.spinner("Reading and indexing documents..."):
                for uploaded in uploaded_files:
                    suffix = Path(uploaded.name).suffix
                    tmp_path = None
                    try:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                            tmp.write(uploaded.getbuffer())
                            tmp_path = Path(tmp.name)

                        docs = load_document(tmp_path, display_name=uploaded.name)
                        all_docs.extend(docs)
                        processed_names.append(uploaded.name)
                    except Exception as exc:
                        errors.append(f"**{uploaded.name}**: {exc}")
                    finally:
                        if tmp_path and tmp_path.exists():
                            tmp_path.unlink(missing_ok=True)

                for err in errors:
                    st.error(err)

                if all_docs:
                    try:
                        embeddings = get_embeddings()
                        vectorstore, chunk_count = build_vectorstore(
                            documents=all_docs,
                            embeddings=embeddings,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                        )
                        st.session_state.vectorstore = vectorstore
                        st.session_state.indexed_files = processed_names
                        st.session_state.chunk_count = chunk_count
                        st.session_state.messages = []
                        st.success(f"Indexed {len(processed_names)} file(s) into {chunk_count} chunks.")
                    except Exception as exc:
                        st.error(f"Failed to index documents: {exc}")

    if st.session_state.indexed_files:
        st.divider()
        st.subheader("Indexed Files")
        st.caption(f"{st.session_state.chunk_count} searchable chunks")
        for fname in st.session_state.indexed_files:
            st.write(f"- {fname}")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Render existing chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        sources = message.get("sources")
        if sources:
            with st.expander("Sources"):
                for src in sources:
                    st.markdown(f"**{src['label']}**")
                    st.caption(src["snippet"])

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    if st.session_state.vectorstore is None:
        st.warning("Upload and process at least one document in the sidebar first.")
        st.stop()

    if not groq_api_key.strip():
        st.warning("Enter your Groq API key in the sidebar (or set GROQ_API_KEY in `.env`).")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer, source_docs = answer_question(
                    vectorstore=st.session_state.vectorstore,
                    question=prompt,
                    groq_api_key=groq_api_key.strip(),
                    model_name=model_name,
                    top_k=top_k,
                    chat_history=st.session_state.messages[:-1],
                )
            except Exception as exc:
                st.error(f"Error generating answer: {exc}")
                st.stop()

        st.markdown(answer)

        sources_payload = []
        for doc in source_docs:
            snippet = doc.page_content.strip().replace("\n", " ")
            if len(snippet) > 300:
                snippet = snippet[:300] + "..."
            sources_payload.append(
                {
                    "label": format_source_label(doc.metadata),
                    "snippet": snippet,
                }
            )

        if sources_payload:
            with st.expander("Sources"):
                for src in sources_payload:
                    st.markdown(f"**{src['label']}**")
                    st.caption(src["snippet"])

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources_payload}
    )
