"""Turn retrieved passages into an answer. Uses an LLM when configured, otherwise returns the best passages."""
from __future__ import annotations

import os

from .ingest import Chunk

SYSTEM_PROMPT = (
    "You answer questions using only the numbered passages provided. "
    "Cite passages like [1] or [2]. If the passages do not contain the answer, "
    "say you could not find it in the documents. Do not use outside knowledge."
)


def build_prompt(question: str, hits: list[tuple[Chunk, float]]) -> str:
    context = "\n\n".join(
        f"[{i}] ({c.doc_id}, page {c.page})\n{c.text}" for i, (c, _) in enumerate(hits, start=1)
    )
    return f"Passages:\n{context}\n\nQuestion: {question}"


def answer(question: str, hits: list[tuple[Chunk, float]]) -> str:
    if not os.getenv("OPENAI_API_KEY"):
        # Offline mode: return the most relevant passage verbatim.
        best, _ = hits[0]
        return f"(offline mode, no LLM configured) Most relevant passage from {best.doc_id}, page {best.page}: {best.text}"

    from openai import OpenAI

    resp = OpenAI().chat.completions.create(
        model=os.getenv("CHAT_MODEL", "gpt-4o-mini"),
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, hits)},
        ],
    )
    return resp.choices[0].message.content.strip()
