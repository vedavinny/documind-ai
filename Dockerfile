# Dockerfile
# ─────────────────────────────────────────────────────────────────
# Multi-stage isn't needed here — single image runs both services.
# In production you'd split backend and frontend into separate containers.
# ─────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# System deps for PyMuPDF
RUN apt-get update && apt-get install -y --no-install-recommends \
    libmupdf-dev gcc g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# Create data directories
RUN mkdir -p data/uploads data/faiss_index

# Expose ports for FastAPI and Streamlit
EXPOSE 8000 8501

# Default: run backend (override in docker-compose for frontend)
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
