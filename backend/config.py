# backend/config.py
# ─────────────────────────────────────────────
# All settings in one place. Change values here.
# ─────────────────────────────────────────────

import os

# ── Groq / LLM ──────────────────────────────
GROQ_API_KEY   = os.getenv("GROQ_API_KEY", "your_groq_api_key_here")
LLM_MODEL      = "llama-3.1-8b-instant"   # Free, fast. Upgrade to llama3-70b for better quality.
LLM_TEMP       = 0.2                # Low = more factual, less creative
MAX_TOKENS     = 1024

# ── Embeddings ───────────────────────────────
EMBED_MODEL    = "all-MiniLM-L6-v2" # Small, fast, runs on CPU — perfect for laptops
EMBED_DIM      = 384                # Output dimension of above model

# ── Chunking ─────────────────────────────────
CHUNK_SIZE     = 500    # characters per chunk
CHUNK_OVERLAP  = 50     # overlap between chunks to preserve context at boundaries

# ── Retrieval ────────────────────────────────
TOP_K          = 3      # how many chunks to retrieve per query

# ── Storage ──────────────────────────────────
UPLOAD_DIR     = "data/uploads"
FAISS_INDEX_DIR = "data/faiss_index"

# ── App ──────────────────────────────────────
APP_TITLE      = "DocuMind AI"
APP_ICON       = "🧠"
BACKEND_URL    = "http://localhost:8000"
