from __future__ import annotations

import uuid
from typing import Dict, List, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]

_NON_CHAT_KEYWORDS = (
    "whisper",
    "tts",
    "playai",
    "guard",
    "embed",
    "rerank",
    "distil",
    "orpheus",
    "safeguard",
)


def list_available_groq_models(groq_api_key: str) -> List[str]:
    """Fetch chat-capable Groq models currently available to this API key."""
    try:
        from groq import Groq

        client = Groq(api_key=groq_api_key)
        response = client.models.list()
        models = sorted(
            m.id
            for m in response.data
            if getattr(m, "id", None)
            and not any(k in m.id.lower() for k in _NON_CHAT_KEYWORDS)
        )
        # Prefer versatile/llama/qwen chat models near the top if present
        preferred = [
            m for m in models
            if any(p in m.lower() for p in ("llama-3.3", "llama-3.1", "llama-4", "gpt-oss", "qwen"))
        ]
        others = [m for m in models if m not in preferred]
        ordered = preferred + others
        return ordered or GROQ_MODELS
    except Exception:
        return GROQ_MODELS

SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly using the provided document context.
Rules:
1. Base your answer only on the context below.
2. If the answer is not found in the context, say clearly: "I couldn't find that in the uploaded documents."
3. Be concise, accurate, and mention the source file name when helpful.

Context:
{context}"""


def load_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Load local CPU Hugging Face embeddings."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vectorstore(
    documents: List[Document],
    embeddings: HuggingFaceEmbeddings,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> Tuple[Chroma, int]:
    """Split documents into chunks and index them in an in-memory Chroma vector store."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("No readable text could be extracted from the uploaded files.")

    collection_name = f"doc_chat_{uuid.uuid4().hex[:10]}"
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
    )
    return vectorstore, len(chunks)


def _format_context(docs: List[Document]) -> str:
    formatted: List[str] = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        location_parts: List[str] = []
        if "page" in doc.metadata:
            location_parts.append(f"page {doc.metadata['page']}")
        if "sheet" in doc.metadata:
            location_parts.append(f"sheet {doc.metadata['sheet']}")
        if "row" in doc.metadata:
            location_parts.append(f"row {doc.metadata['row']}")
        label = f"{source} ({', '.join(location_parts)})" if location_parts else source
        formatted.append(f"[Source: {label}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def retrieve_only(
    vectorstore: Chroma,
    question: str,
    top_k: int = 4,
    min_similarity: float = 0.30,
) -> Tuple[str, List[Document]]:
    """Extractive / Retrieval-only mode: return passages meeting min_similarity (0–1)."""
    results = vectorstore.similarity_search_with_score(question, k=top_k)
    if not results:
        return "I couldn't find that in the uploaded documents.", []

    # With normalized embeddings, Chroma squared L2 distance = 2 - 2 * cosine_similarity
    scored = [(doc, max(0.0, min(1.0, 1.0 - (distance / 2.0)))) for doc, distance in results]
    filtered = [(doc, sim) for doc, sim in scored if sim >= min_similarity]
    if not filtered:
        return "I couldn't find that in the uploaded documents.", []

    source_docs: List[Document] = []
    parts: List[str] = ["**Top matching passages (no API key / extractive mode):**"]
    for rank, (doc, sim) in enumerate(filtered, start=1):
        source_docs.append(doc)
        source = doc.metadata.get("source", "Unknown")
        location_parts: List[str] = []
        if "page" in doc.metadata:
            location_parts.append(f"Page {doc.metadata['page']}")
        if "sheet" in doc.metadata:
            location_parts.append(f"Sheet {doc.metadata['sheet']}")
        if "row" in doc.metadata:
            location_parts.append(f"Row {doc.metadata['row']}")
        label = f"{source} — {', '.join(location_parts)}" if location_parts else source
        snippet = doc.page_content.strip()
        if len(snippet) > 600:
            snippet = snippet[:600] + "..."
        parts.append(f"**{rank}. {label}** *(similarity: `{sim:.2f}`)*\n\n{snippet}")

    return "\n\n---\n\n".join(parts), source_docs


def answer_question(
    vectorstore: Chroma,
    question: str,
    groq_api_key: str,
    model_name: str = GROQ_MODELS[0],
    top_k: int = 4,
    chat_history: List[Dict[str, str]] | None = None,
) -> Tuple[str, List[Document]]:
    """Retrieve relevant chunks and generate an answer using Groq."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    source_docs = retriever.invoke(question)
    context = _format_context(source_docs)

    messages: List[Tuple[str, str]] = [("system", SYSTEM_PROMPT)]

    # Include last few turns for light follow-up context
    if chat_history:
        for msg in chat_history[-6:]:
            role = msg.get("role")
            content = msg.get("content", "")
            if role in {"user", "assistant"} and content:
                # Escape curly braces so ChatPromptTemplate doesn't treat them as variables
                safe_content = content.replace("{", "{{").replace("}", "}}")
                messages.append((role, safe_content))

    messages.append(("human", "{question}"))

    prompt = ChatPromptTemplate.from_messages(messages)
    llm = ChatGroq(
        api_key=groq_api_key,
        model=model_name,
        temperature=0,
    )

    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})
    return response.content, source_docs


def extractive_summary(documents: List[Document], max_chars_per_file: int = 700) -> str:
    """No-API-key summary: shows key excerpt and stats for every uploaded document."""
    by_file: Dict[str, List[Document]] = {}
    for doc in documents:
        name = doc.metadata.get("source", "Unknown file")
        by_file.setdefault(name, []).append(doc)

    if not by_file:
        return "No documents uploaded yet."

    parts: List[str] = ["**Document Overview (no API key / extractive mode):**"]
    for name, docs in by_file.items():
        combined = " ".join(d.page_content.strip().replace("\n", " ") for d in docs if d.page_content.strip())
        excerpt = combined[:max_chars_per_file] + ("..." if len(combined) > max_chars_per_file else "")
        parts.append(
            f"**{name}** *({len(docs)} section(s)/page(s), {len(combined):,} chars)*\n\n{excerpt}"
        )
    return "\n\n---\n\n".join(parts)


def summarize_all_documents(
    documents: List[Document],
    groq_api_key: str,
    model_name: str = GROQ_MODELS[0],
    batch_chars: int = 6000,
) -> str:
    """Full-document map-reduce summary across all uploaded files using Groq."""
    if not documents:
        return "No documents uploaded yet."

    llm = ChatGroq(
        api_key=groq_api_key,
        model=model_name,
        temperature=0,
    )

    by_file: Dict[str, str] = {}
    for doc in documents:
        name = doc.metadata.get("source", "Unknown file")
        text = doc.page_content.strip()
        if text:
            by_file[name] = (by_file.get(name, "") + "\n\n" + text).strip()

    file_summaries: List[str] = []
    for name, full_text in by_file.items():
        chunks = [full_text[i : i + batch_chars] for i in range(0, len(full_text), batch_chars)]
        if len(chunks) == 1:
            prompt = ChatPromptTemplate.from_template(
                "Summarize the document below clearly in concise bullet points. "
                "Include the main topic, key facts, and conclusions.\n\n"
                "Document ({name}):\n{text}"
            )
            summary = (prompt | llm).invoke({"name": name, "text": chunks[0]}).content.strip()
        else:
            partials: List[str] = []
            map_prompt = ChatPromptTemplate.from_template(
                "Summarize the key points from this section of '{name}' concisely.\n\n{text}"
            )
            for idx, chunk in enumerate(chunks, start=1):
                part = (map_prompt | llm).invoke(
                    {"name": f"{name} (part {idx}/{len(chunks)})", "text": chunk}
                ).content.strip()
                partials.append(part)
            reduce_prompt = ChatPromptTemplate.from_template(
                "Combine these section summaries of '{name}' into one clear, concise summary "
                "with bullet points.\n\n{summaries}"
            )
            summary = (reduce_prompt | llm).invoke(
                {"name": name, "summaries": "\n\n".join(partials)}
            ).content.strip()

        file_summaries.append(f"### {name}\n{summary}")

    if len(file_summaries) == 1:
        return file_summaries[0]

    combined_prompt = ChatPromptTemplate.from_template(
        "Below are summaries of multiple uploaded documents. Start with a brief 2-3 sentence "
        "overall summary across all documents, then keep each document's key points organized "
        "under its filename heading.\n\n{summaries}"
    )
    return (combined_prompt | llm).invoke({"summaries": "\n\n".join(file_summaries)}).content.strip()
