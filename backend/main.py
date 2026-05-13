# backend/main.py
# ─────────────────────────────────────────────────────────────────
# FastAPI REST API — exposes 4 endpoints:
#
#   POST /upload     → upload & ingest a document
#   POST /query      → ask a question, get an answer
#   POST /reset      → clear the index
#   GET  /stats      → index info (chunk count, models used)
#   GET  /health     → simple ping
# ─────────────────────────────────────────────────────────────────

import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.rag_pipeline import ingest_file, query, reset_index, get_stats
from backend.config import UPLOAD_DIR, APP_TITLE, APP_ICON

# ── App setup ───────────────────────────────────────────────────
app = FastAPI(
    title=f"{APP_ICON} {APP_TITLE}",
    description="RAG-Powered Document Q&A System using LangChain + FAISS + LLaMA-3",
    version="1.0.0"
)

# Allow Streamlit frontend to call this API (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

os.makedirs(UPLOAD_DIR, exist_ok=True)


# ── Request/Response models ──────────────────────────────────────
class QueryRequest(BaseModel):
    question: str
    top_k: int = 3   # how many chunks to retrieve


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    question: str


# ── Endpoints ────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Quick ping to check if the server is running."""
    return {"status": "ok", "app": APP_TITLE}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF or TXT file.
    The file is saved to disk, then ingested into the FAISS index.
    """
    # Validate file type
    allowed = {".pdf", ".txt", ".md"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {allowed}"
        )

    # Save to uploads folder
    save_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Ingest (parse → chunk → embed → index)
    try:
        result = ingest_file(save_path)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    return result


@app.post("/query", response_model=QueryResponse)
def ask_question(req: QueryRequest):
    """
    Ask a question about the uploaded documents.
    Returns the LLM answer + source chunk references.
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = query(req.question, top_k=req.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

    return result


@app.post("/reset")
def reset():
    """Clear the FAISS index. Use before uploading a completely new document set."""
    return reset_index()


@app.get("/stats")
def stats():
    """Return index statistics (chunk count, models, settings)."""
    return get_stats()


# ── Run directly (dev mode) ──────────────────────────────────────
# Usage: python -m backend.main
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
