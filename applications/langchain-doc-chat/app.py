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
    extractive_summary,
    list_available_groq_models,
    load_embeddings,
    retrieve_only,
    summarize_all_documents,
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
    st.session_state.setdefault("all_docs", [])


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

@st.cache_data(ttl=300, show_spinner=False)
def get_groq_models(api_key: str) -> List[str]:
    if not api_key.strip():
        return GROQ_MODELS
    return list_available_groq_models(api_key.strip())


def get_default_api_key() -> str:
    env_key = os.getenv("GROQ_API_KEY", "")
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GROQ_API_KEY", ""))
    except Exception:
        return ""


MODE_GROQ = "Groq API (LLM Answer)"
MODE_EXTRACTIVE = "Extractive / Retrieval-Only (No API Key)"
MODE_BOTH = "Compare Both (Side-by-Side)"

with st.sidebar:
    st.header("1. Mode & Model Settings")
    mode = st.radio(
        "Answer Mode",
        options=[MODE_BOTH, MODE_GROQ, MODE_EXTRACTIVE],
        index=0,
        help="Use Retrieval-Only with zero API key, Groq API for full LLM answers, or compare both.",
    )
    server_key = get_default_api_key()
    groq_api_key = ""
    model_name = GROQ_MODELS[0]
    if mode in {MODE_GROQ, MODE_BOTH}:
        user_key = st.text_input(
            "Groq API Key (optional if configured in Secrets)",
            value="",
            type="password",
            help="Get a free API key at https://console.groq.com. Server secrets are never shown here.",
        )
        groq_api_key = user_key.strip() or server_key
        if not user_key.strip() and server_key:
            st.caption("Using server-configured `GROQ_API_KEY` (hidden).")
        available_models = get_groq_models(groq_api_key)
        model_name = st.selectbox("Groq Model", options=available_models, index=0)
    else:
        st.caption("No API key required in Extractive / Retrieval-Only mode.")

    with st.expander("Advanced RAG Settings"):
        chunk_size = st.slider("Chunk size", 300, 2000, 1000, step=100)
        chunk_overlap = st.slider("Chunk overlap", 0, 400, 150, step=25)
        top_k = st.slider("Chunks to retrieve (k)", 1, 10, 4)
        min_similarity = st.slider(
            "Min similarity (Extractive cutoff)",
            min_value=0.0,
            max_value=0.9,
            value=0.30,
            step=0.05,
            help="Higher = stricter matching. Below this score, Extractive mode returns: \"I couldn't find that in the uploaded documents.\"",
        )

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
                        st.session_state.all_docs = all_docs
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

# Front-page quick action: Summarize All Documents
action_col1, action_col2 = st.columns([2, 5])
with action_col1:
    summarize_clicked = st.button(
        "📝 Summarize All Documents",
        type="primary",
        use_container_width=True,
        disabled=not st.session_state.all_docs,
    )
with action_col2:
    if st.session_state.indexed_files:
        st.caption(
            f"Ready to summarize {len(st.session_state.indexed_files)} file(s) "
            f"({st.session_state.chunk_count} chunks) across all pages."
        )
    else:
        st.caption("Upload and process documents in the sidebar to enable summarization.")

if summarize_clicked:
    needs_key = mode in {MODE_GROQ, MODE_BOTH}
    if needs_key and not groq_api_key.strip():
        st.warning(
            "Enter your Groq API key in the sidebar (or switch to **Extractive / Retrieval-Only (No API Key)**)."
        )
    else:
        st.session_state.messages.append({"role": "user", "content": "Summarize all uploaded documents."})
        with st.spinner("Summarizing all documents (every page/chunk)..."):
            try:
                if mode == MODE_EXTRACTIVE:
                    summary_text = extractive_summary(st.session_state.all_docs)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": summary_text, "sources": []}
                    )
                elif mode == MODE_GROQ:
                    summary_text = summarize_all_documents(
                        documents=st.session_state.all_docs,
                        groq_api_key=groq_api_key.strip(),
                        model_name=model_name,
                    )
                    st.session_state.messages.append(
                        {"role": "assistant", "content": summary_text, "sources": []}
                    )
                else:
                    ext_text = extractive_summary(st.session_state.all_docs)
                    llm_text = summarize_all_documents(
                        documents=st.session_state.all_docs,
                        groq_api_key=groq_api_key.strip(),
                        model_name=model_name,
                    )
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": llm_text,
                            "sources": [],
                            "comparison": {
                                "llm_answer": llm_text,
                                "retrieval_answer": ext_text,
                            },
                        }
                    )
                st.rerun()
            except Exception as exc:
                st.error(f"Error summarizing documents: {exc}")

# Render existing chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        comparison = message.get("comparison")
        if comparison:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Groq API (LLM Answer)")
                st.markdown(comparison["llm_answer"])
            with col2:
                st.markdown("#### Extractive / Retrieval-Only")
                st.markdown(comparison["retrieval_answer"])
        else:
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

    needs_key = mode in {MODE_GROQ, MODE_BOTH}
    if needs_key and not groq_api_key.strip():
        st.warning(
            "Enter your Groq API key in the sidebar (or switch to **Extractive / Retrieval-Only (No API Key)**)."
        )
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    comparison_payload = None
    answer = ""
    source_docs = []

    with st.chat_message("assistant"):
        with st.spinner("Searching & generating..."):
            try:
                if mode == MODE_EXTRACTIVE:
                    answer, source_docs = retrieve_only(
                        vectorstore=st.session_state.vectorstore,
                        question=prompt,
                        top_k=top_k,
                        min_similarity=min_similarity,
                    )
                elif mode == MODE_GROQ:
                    answer, source_docs = answer_question(
                        vectorstore=st.session_state.vectorstore,
                        question=prompt,
                        groq_api_key=groq_api_key.strip(),
                        model_name=model_name,
                        top_k=top_k,
                        chat_history=st.session_state.messages[:-1],
                    )
                else:
                    retrieval_answer, retrieval_docs = retrieve_only(
                        vectorstore=st.session_state.vectorstore,
                        question=prompt,
                        top_k=top_k,
                        min_similarity=min_similarity,
                    )
                    llm_answer, source_docs = answer_question(
                        vectorstore=st.session_state.vectorstore,
                        question=prompt,
                        groq_api_key=groq_api_key.strip(),
                        model_name=model_name,
                        top_k=top_k,
                        chat_history=st.session_state.messages[:-1],
                    )
                    if not source_docs:
                        source_docs = retrieval_docs
                    comparison_payload = {
                        "llm_answer": llm_answer,
                        "retrieval_answer": retrieval_answer,
                    }
                    answer = llm_answer
            except Exception as exc:
                st.error(f"Error generating answer: {exc}")
                st.stop()

        if comparison_payload:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Groq API (LLM Answer)")
                st.markdown(comparison_payload["llm_answer"])
            with col2:
                st.markdown("#### Extractive / Retrieval-Only")
                st.markdown(comparison_payload["retrieval_answer"])
        else:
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
        {
            "role": "assistant",
            "content": answer,
            "sources": sources_payload,
            "comparison": comparison_payload,
        }
    )
