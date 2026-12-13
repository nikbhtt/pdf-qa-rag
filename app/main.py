"""FastAPI service: upload PDFs, ask questions, get answers with page-level sources."""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .answer import answer
from .embeddings import HashingEmbedder, OpenAIEmbedder
from .ingest import pdf_to_chunks
from .store import VectorStore

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.2"))
MAX_UPLOAD_MB = 20

embedder = OpenAIEmbedder() if os.getenv("OPENAI_API_KEY") else HashingEmbedder()
store = VectorStore.load(DATA_DIR, embedder.dim)

app = FastAPI(title="PDF Q&A (RAG demo)", version="1.0.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=4, ge=1, le=10)


class Source(BaseModel):
    document: str
    page: int
    score: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    latency_ms: int


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(store), "embedder": type(embedder).__name__}


@app.post("/documents", status_code=201)
async def upload(file: UploadFile = File(...)) -> dict:
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB} MB")
    doc_id = re.sub(r"[^\w.-]", "_", file.filename)
    try:
        chunks = pdf_to_chunks(data, doc_id)
    except Exception as exc:  # pypdf raises several error types for broken files
        raise HTTPException(422, f"Could not read PDF: {exc}") from exc
    if not chunks:
        raise HTTPException(422, "No extractable text (scanned PDF? OCR is not included in this demo)")
    replaced = store.remove_document(doc_id)
    store.add(chunks, embedder.embed([c.text for c in chunks]))
    store.save(DATA_DIR)
    return {"document": doc_id, "chunks": len(chunks), "replaced_chunks": replaced}


@app.get("/documents")
def list_documents() -> dict:
    counts: dict[str, int] = {}
    for c in store.chunks:
        counts[c.doc_id] = counts.get(c.doc_id, 0) + 1
    return {"documents": [{"document": d, "chunks": n} for d, n in sorted(counts.items())]}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if not len(store):
        raise HTTPException(409, "Upload at least one PDF first")
    start = time.perf_counter()
    hits = store.search(embedder.embed([req.question])[0], req.k)
    hits = [(c, s) for c, s in hits if s >= MIN_SCORE]
    if not hits:
        text = "I could not find this in the uploaded documents."
    else:
        text = answer(req.question, hits)
    return AskResponse(
        answer=text,
        sources=[Source(document=c.doc_id, page=c.page, score=round(s, 3), excerpt=c.text[:300]) for c, s in hits],
        latency_ms=int((time.perf_counter() - start) * 1000),
    )
