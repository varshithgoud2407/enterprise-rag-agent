"""
FastAPI service for the Enterprise RAG Pipeline.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
import tempfile, shutil, os
from pathlib import Path
from functools import lru_cache

from src.rag_pipeline import RAGPipeline, RAGConfig

app = FastAPI(
    title="Enterprise RAG Pipeline",
    description="Production-grade Retrieval-Augmented Generation API.",
    version="1.0.0",
)

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=5)


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    return RAGPipeline(config=RAGConfig())


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    """Upload and index a PDF or TXT document."""
    suffix = Path(file.filename).suffix
    if suffix not in {".pdf", ".txt"}:
        raise HTTPException(400, "Only .pdf and .txt files are supported.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        count = get_pipeline().ingest(tmp_path)
        return {"filename": file.filename, "chunks_indexed": count}
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc
    finally:
        os.unlink(tmp_path)


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Query the knowledge base with a natural language question."""
    try:
        result = get_pipeline().query(request.question)
        return QueryResponse(question=request.question, **result)
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc
