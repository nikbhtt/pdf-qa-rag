"""A small in-memory vector store with cosine search, persisted to disk as .npz + .json."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .ingest import Chunk


class VectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.chunks: list[Chunk] = []

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if vectors.shape != (len(chunks), self.dim):
            raise ValueError(f"expected {(len(chunks), self.dim)}, got {vectors.shape}")
        self.vectors = np.vstack([self.vectors, vectors])
        self.chunks.extend(chunks)

    def remove_document(self, doc_id: str) -> int:
        keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
        removed = len(self.chunks) - len(keep)
        self.vectors = self.vectors[keep]
        self.chunks = [self.chunks[i] for i in keep]
        return removed

    def search(self, query: np.ndarray, k: int = 4) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        scores = self.vectors @ query.reshape(-1)
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path / "vectors.npz", vectors=self.vectors)
        (path / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]))

    @classmethod
    def load(cls, path: Path, dim: int) -> "VectorStore":
        store = cls(dim)
        if (path / "chunks.json").exists():
            store.chunks = [Chunk(**c) for c in json.loads((path / "chunks.json").read_text())]
            store.vectors = np.load(path / "vectors.npz")["vectors"]
        return store
