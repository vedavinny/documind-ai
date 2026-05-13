# backend/rag_pipeline.py
# ─────────────────────────────────────────────────────────────────
# The heart of DocuMind AI.
# Steps:
#   1. INGEST  — Parse PDF/TXT → split into chunks → embed → store in FAISS
#   2. QUERY   — Embed question → retrieve top-K chunks → build prompt → call LLM
# ─────────────────────────────────────────────────────────────────

import os
import re
from groq import Groq
import fitz  # PyMuPDF — for PDF parsing
from dotenv import load_dotenv

from backend.vector_store import VectorStore
from backend.config import (
    GROQ_API_KEY, LLM_MODEL, LLM_TEMP, MAX_TOKENS,
    CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, UPLOAD_DIR
)

# ── Load environment variables ──────────────────────────────────
load_dotenv()


# ── Module-level singletons ──────────────────────────────────────
# Created once when the app starts; reused across all requests.
vector_store = VectorStore()
groq_client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


# ════════════════════════════════════════════════════════════════
# STEP 1 — INGESTION
# ════════════════════════════════════════════════════════════════

def parse_pdf(filepath: str) -> str:
    """Extract all text from a PDF using PyMuPDF."""
    doc  = fitz.open(filepath)
    text = ""
    for page_num, page in enumerate(doc):
        page_text = page.get_text("text")
        # Tag each page so we can show source references later
        text += f"\n\n[PAGE {page_num + 1}]\n{page_text}"
    doc.close()
    return text


def parse_txt(filepath: str) -> str:
    """Read a plain text file."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_text(text: str, source: str) -> list[dict]:
    """
    Split a long string into overlapping chunks.

    Why overlap? So that a sentence spanning two chunks isn't lost.

    Returns a list of:
        {"text": "...", "source": "filename.pdf", "chunk_id": 0}
    """
    chunks  = []
    start   = 0
    chunk_id = 0

    while start < len(text):
        end  = start + CHUNK_SIZE
        chunk_text_str = text[start:end].strip()

        if chunk_text_str:   # skip empty chunks
            chunks.append({
                "text"    : chunk_text_str,
                "source"  : source,
                "chunk_id": chunk_id
            })
            chunk_id += 1

        # Move forward, but step back by CHUNK_OVERLAP to preserve context
        start = end - CHUNK_OVERLAP

    return chunks


def ingest_file(filepath: str) -> dict:
    """
    Full ingestion pipeline for one file.
    Parse → Chunk → Embed → Store in FAISS.

    Returns a summary dict with stats.
    """
    filename = os.path.basename(filepath)
    ext      = os.path.splitext(filename)[1].lower()

    # 1. Parse
    if ext == ".pdf":
        raw_text = parse_pdf(filepath)
    elif ext in (".txt", ".md"):
        raw_text = parse_txt(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use PDF or TXT.")

    if not raw_text.strip():
        raise ValueError("Document appears to be empty or unreadable.")

    # 2. Chunk
    chunks = chunk_text(raw_text, source=filename)

    # 3. Embed + Store
    added = vector_store.add_chunks(chunks)

    # 4. Persist to disk
    vector_store.save()

    return {
        "filename"    : filename,
        "total_chars" : len(raw_text),
        "total_chunks": added,
        "message"     : f"✅ Ingested '{filename}' → {added} chunks indexed."
    }


# ════════════════════════════════════════════════════════════════
# STEP 2 — QUERYING  (The actual RAG loop)
# ════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are DocuMind AI, a helpful assistant that answers questions 
strictly based on the provided document context.

Rules:
- Answer ONLY from the context below. Do not use outside knowledge.
- If the answer is not in the context, say: "I couldn't find that in the uploaded document."
- Keep answers clear and concise.
- Do not mention raw context labels or chunk formatting in the final answer.
- Keep the response natural and user-friendly.
- Mention only source filenames if necessary.
"""

def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    """
    Combine retrieved chunks + user question into a single prompt.
    This is the key idea in RAG: ground the LLM in real text.
    """
    context_blocks = []
    for i, chunk in enumerate(retrieved_chunks):
        context_blocks.append(
            f"[Context {i+1} | Source: {chunk['source']} | Chunk #{chunk['chunk_id']}]\n"
            f"{chunk['text']}"
        )

    context_str = "\n\n".join(context_blocks)

    return f"""Here is context extracted from the document:

{context_str}

---
Question: {question}

Answer based only on the context above:"""


def query(question: str, top_k: int = TOP_K) -> dict:
    """
    Full RAG query pipeline:
      1. Embed question
      2. Retrieve top_k chunks from FAISS
      3. Build prompt
      4. Call LLaMA-3 via Groq
      5. Return answer + sources

    Returns:
        {
          "answer"  : "The document says ...",
          "sources" : [{"source": "file.pdf", "chunk_id": 3, "preview": "..."}],
          "question": "What is ...?"
        }
    """
    if vector_store.total_chunks == 0:
        return {
            "answer"  : "⚠️ No documents indexed yet. Please upload a file first.",
            "sources" : [],
            "question": question
        }

    # 1. Retrieve relevant chunks
    retrieved = vector_store.search(question, top_k=top_k)

    if not retrieved:
        return {
            "answer"  : "No relevant content found in the document for your question.",
            "sources" : [],
            "question": question
        }

    # 2. Build the grounded prompt
    prompt = build_prompt(question, retrieved)

    # 3. Call LLaMA-3 via Groq
    response = groq_client.chat.completions.create(
        model      = LLM_MODEL,
        temperature= LLM_TEMP,
        max_tokens = MAX_TOKENS,
        messages   = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt}
        ]
    )

    answer = response.choices[0].message.content.strip()

    # 4. Build source references for UI display
    sources = [
        {
            "source"  : c["source"],
            "chunk_id": c["chunk_id"],
            "preview" : c["text"][:150] + "..."   # first 150 chars as a snippet
        }
        for c in retrieved
    ]

    return {
        "answer"  : answer,
        "sources" : sources,
        "question": question
    }


def reset_index():
    """Clear the vector store (used when starting fresh with new docs)."""
    vector_store.reset()
    vector_store.save()
    return {"message": "Index cleared. Ready for new documents."}


def get_stats() -> dict:
    return {
        "total_chunks": vector_store.total_chunks,
        "model"       : LLM_MODEL,
        "embed_model" : "all-MiniLM-L6-v2",
        "top_k"       : TOP_K
    }
