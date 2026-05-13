# backend/vector_store.py
# ─────────────────────────────────────────────────────────────────
# Manages the FAISS index: build, save, load, and search.
# Think of this as a "smart search index" for your document chunks.
# ─────────────────────────────────────────────────────────────────

import os
import json
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from backend.config import EMBED_MODEL, EMBED_DIM, FAISS_INDEX_DIR, TOP_K


class VectorStore:
    """
    Wraps a FAISS index + metadata store.

    How it works:
      1. Each document chunk is converted to a 384-dim vector (embedding).
      2. FAISS stores all vectors in a flat L2 index.
      3. At query time, the question is embedded → nearest vectors found → 
         original chunk text returned.
    """

    def __init__(self):
        # Load the embedding model once at startup (downloads ~90MB first time)
        print(f"[VectorStore] Loading embedding model: {EMBED_MODEL}")
        self.embed_model = SentenceTransformer(EMBED_MODEL)

        # FAISS index (flat L2 = exact nearest neighbour, fine for <1M vectors)
        self.index = faiss.IndexFlatL2(EMBED_DIM)

        # Parallel list: index position → chunk metadata
        # Each entry: {"text": "...", "source": "file.pdf", "chunk_id": 3}
        self.metadata: list[dict] = []

    # ── Embedding ────────────────────────────────────────────────

    def embed(self, texts: list[str]) -> np.ndarray:
        """Convert a list of strings to a numpy matrix of shape (N, EMBED_DIM)."""
        vectors = self.embed_model.encode(texts, show_progress_bar=False)
        return np.array(vectors, dtype="float32")

    # ── Adding documents ─────────────────────────────────────────

    def add_chunks(self, chunks: list[dict]) -> int:
        """
        Add document chunks to the index.

        Args:
            chunks: list of {"text": str, "source": str, "chunk_id": int}

        Returns:
            Number of chunks added.
        """
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        vectors = self.embed(texts)

        self.index.add(vectors)          # add to FAISS
        self.metadata.extend(chunks)     # store matching metadata

        print(f"[VectorStore] Added {len(chunks)} chunks. Total: {self.index.ntotal}")
        return len(chunks)

    # ── Searching ────────────────────────────────────────────────

    def search(self, query: str, top_k: int = TOP_K) -> list[dict]:
        """
        Find the top_k most relevant chunks for a query.

        Returns:
            List of chunk dicts with an added "score" field (lower = more similar).
        """
        if self.index.ntotal == 0:
            return []

        query_vec = self.embed([query])                         # (1, 384)
        distances, indices = self.index.search(query_vec, top_k)  # search!

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:   # FAISS returns -1 when fewer results than top_k
                continue
            chunk = dict(self.metadata[idx])
            chunk["score"] = float(dist)
            results.append(chunk)

        return results

    # ── Persistence ──────────────────────────────────────────────

    def save(self, path: str = FAISS_INDEX_DIR):
        """Save index and metadata to disk so you don't re-embed on restart."""
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "metadata.pkl"), "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"[VectorStore] Saved to {path}/")

    def load(self, path: str = FAISS_INDEX_DIR) -> bool:
        """Load a previously saved index. Returns True if successful."""
        idx_path  = os.path.join(path, "index.faiss")
        meta_path = os.path.join(path, "metadata.pkl")

        if not os.path.exists(idx_path):
            print("[VectorStore] No saved index found.")
            return False

        self.index = faiss.read_index(idx_path)
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)

        print(f"[VectorStore] Loaded {self.index.ntotal} vectors from {path}/")
        return True

    def reset(self):
        """Clear everything (call when user uploads a new document set)."""
        self.index = faiss.IndexFlatL2(EMBED_DIM)
        self.metadata = []
        print("[VectorStore] Index reset.")

    @property
    def total_chunks(self) -> int:
        return self.index.ntotal
