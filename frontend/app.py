# frontend/app.py
# ─────────────────────────────────────────────────────────────────
# Streamlit chat UI for DocuMind AI.
# Users upload documents and chat with them in a clean interface.
# ─────────────────────────────────────────────────────────────────

import streamlit as st
import requests
import os
import sys

# Allow imports from project root
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from backend.config import BACKEND_URL, APP_TITLE, APP_ICON

# ── Page config ─────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide"
)

# ── Custom CSS (clean, professional look) ────────────────────────
st.markdown("""
<style>
    .main-title   { font-size: 2.2rem; font-weight: 700; color: #1F497D; }
    .sub-title    { color: #555; font-size: 1rem; margin-top: -10px; }
    .source-box   { background: #f0f4ff; border-left: 4px solid #1F497D;
                    padding: 10px 14px; border-radius: 6px; margin: 6px 0;
                    font-size: 0.85rem; color: #333; }
    .stat-badge   { background: #1F497D; color: white; border-radius: 12px;
                    padding: 2px 10px; font-size: 0.8rem; font-weight: 600; }
    .answer-box   { background: #f8fff8; border-left: 4px solid #28a745;
                    padding: 12px 16px; border-radius: 6px; }
</style>
""", unsafe_allow_html=True)

# ── Session state ────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []   # list of {role, content, sources}
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []


# ── Helper: call backend ─────────────────────────────────────────
def backend_get(endpoint: str):
    try:
        r = requests.get(f"{BACKEND_URL}{endpoint}", timeout=10)
        return r.json() if r.ok else None
    except Exception:
        return None

def backend_post(endpoint: str, **kwargs):
    try:
        r = requests.post(f"{BACKEND_URL}{endpoint}", timeout=60, **kwargs)
        return r.json() if r.ok else {"error": r.text}
    except Exception as e:
        return {"error": str(e)}


# ── Check backend health ─────────────────────────────────────────
health = backend_get("/health")
backend_ok = health is not None


# ════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(f"## {APP_ICON} {APP_TITLE}")
    st.caption("RAG-Powered Document Q&A")
    st.divider()

    # Backend status
    if backend_ok:
        st.success("🟢 Backend connected")
    else:
        st.error("🔴 Backend offline — run `uvicorn backend.main:app --reload`")

    st.divider()

    # ── Document Upload ──────────────────────────────────────────
    st.subheader("📄 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF or TXT file",
        type=["pdf", "txt", "md"],
        help="Upload any document to start asking questions about it."
    )

    if uploaded_file:
        col1, col2 = st.columns(2)
        with col1:
            if st.button("⚡ Process", use_container_width=True, type="primary"):
                with st.spinner("Parsing → Chunking → Embedding..."):
                    result = backend_post(
                        "/upload",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue())}
                    )
                if "error" in result:
                    st.error(f"Error: {result['error']}")
                else:
                    st.success(result.get("message", "Done!"))
                    st.info(f"📊 {result.get('total_chunks', '?')} chunks indexed")
                    if uploaded_file.name not in st.session_state.indexed_files:
                        st.session_state.indexed_files.append(uploaded_file.name)

        with col2:
            if st.button("🗑️ Reset", use_container_width=True):
                result = backend_post("/reset")
                st.warning("Index cleared.")
                st.session_state.indexed_files = []
                st.session_state.chat_history  = []

    # ── Indexed files list ───────────────────────────────────────
    if st.session_state.indexed_files:
        st.divider()
        st.subheader("📚 Indexed Files")
        for fname in st.session_state.indexed_files:
            st.markdown(f"✅ `{fname}`")

    # ── Stats ────────────────────────────────────────────────────
    st.divider()
    st.subheader("⚙️ System Info")
    stats = backend_get("/stats")
    if stats:
        st.markdown(f"**Chunks indexed:** `{stats.get('total_chunks', 0)}`")
        st.markdown(f"**LLM:** `{stats.get('model', '-')}`")
        st.markdown(f"**Embeddings:** `{stats.get('embed_model', '-')}`")
        st.markdown(f"**Top-K retrieval:** `{stats.get('top_k', 3)}`")

    st.divider()
    st.caption("Built by Veda Vineetha Moturi · github.com/vedavinny")


# ════════════════════════════════════════════════════════════════
# MAIN PANEL — Chat Interface
# ════════════════════════════════════════════════════════════════
st.markdown('<div class="main-title">🧠 DocuMind AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Ask anything about your uploaded documents.</div>',
            unsafe_allow_html=True)
st.divider()

# ── Display chat history ─────────────────────────────────────────
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show source references under assistant messages
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(f"📎 {len(msg['sources'])} source chunk(s) used"):
                for i, src in enumerate(msg["sources"]):
                    st.markdown(
                        f'<div class="source-box">'
                        f'<b>Chunk {i+1}</b> · {src["source"]} · Chunk #{src["chunk_id"]}<br>'
                        f'<em>{src["preview"]}</em>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

# ── Chat input ───────────────────────────────────────────────────
user_question = st.chat_input(
    "Ask a question about your document...",
    disabled=not backend_ok
)

if user_question:
    # Show user message
    st.session_state.chat_history.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    # Call backend
    with st.chat_message("assistant"):
        with st.spinner("Searching document and generating answer..."):
            result = backend_post("/query", json={"question": user_question, "top_k": 3})

        if "error" in result:
            answer  = f"❌ Error: {result['error']}"
            sources = []
        else:
            answer  = result.get("answer", "No answer returned.")
            sources = result.get("sources", [])

        # Display answer
        st.markdown(answer)

        # Display sources
        if sources:
            with st.expander(f"📎 {len(sources)} source chunk(s) used"):
                for i, src in enumerate(sources):
                    st.markdown(
                        f'<div class="source-box">'
                        f'<b>Chunk {i+1}</b> · {src["source"]} · Chunk #{src["chunk_id"]}<br>'
                        f'<em>{src["preview"]}</em>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

    # Save to history
    st.session_state.chat_history.append({
        "role"   : "assistant",
        "content": answer,
        "sources": sources
    })

# ── Empty state ──────────────────────────────────────────────────
if not st.session_state.chat_history:
    st.markdown("""
    ### 👋 Getting Started
    1. **Upload** a PDF or TXT file using the sidebar
    2. Click **Process** to index the document
    3. **Ask anything** in the chat box below

    ---
    **Example questions you can ask:**
    - *"What is the main topic of this document?"*
    - *"Summarize the key findings."*
    - *"What does it say about [specific topic]?"*
    - *"List all the recommendations mentioned."*
    """)
