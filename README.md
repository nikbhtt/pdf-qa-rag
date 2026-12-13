# PDF Q&A: a small RAG service with FastAPI

Upload PDFs, ask questions in plain English, and get an answer together with the
document and page it came from. If the documents don't contain the answer, the
service says so instead of guessing.

## How it works

1. **Ingest**: text is pulled from each PDF page, cleaned (hyphenation, soft
   hyphens, whitespace), and split into ~800-character chunks on sentence
   boundaries with a 150-character overlap. Each chunk keeps its page number.
2. **Embed and store**: chunks are embedded with OpenAI `text-embedding-3-small`
   and stored in a small NumPy vector store that persists to disk.
   Re-uploading a file replaces its old chunks.
3. **Retrieve**: the question is embedded and the top-k chunks are found by
   cosine similarity. Chunks below a minimum score are dropped.
4. **Answer**: the remaining passages go to the chat model with instructions to
   answer only from them and cite passages like `[1]`.

Without an `OPENAI_API_KEY` the service runs in offline mode: a local hashing
embedder and an extractive answer (the best passage). That's also what the
tests use, so they run with no key and no network.

## Run it

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...        # optional
uvicorn app.main:app --reload
```

Or with Docker:

```bash
docker build -t pdf-qa .
docker run -p 8000:8000 -e OPENAI_API_KEY=$OPENAI_API_KEY pdf-qa
```

Interactive API docs: http://localhost:8000/docs

## API

| Method | Path         | What it does                                 |
|--------|--------------|----------------------------------------------|
| POST   | `/documents` | Upload a PDF (multipart field `file`)        |
| GET    | `/documents` | List indexed documents and chunk counts      |
| POST   | `/ask`       | `{"question": "...", "k": 4}` → answer + sources |
| GET    | `/health`    | Status, chunk count, embedder in use         |

Example:

```bash
curl -F file=@handbook.pdf localhost:8000/documents
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How many days of annual leave do we get?"}'
```

```json
{
  "answer": "Annual leave is 24 days per year, and up to 5 unused days can be carried over [1].",
  "sources": [{"document": "handbook.pdf", "page": 1, "score": 0.62, "excerpt": "Employee Handbook. Annual leave is 24 days per year..."}],
  "latency_ms": 840
}
```

## Settings

| Env var       | Default        | Meaning                                       |
|---------------|----------------|-----------------------------------------------|
| `OPENAI_API_KEY` | (unset)     | Enables OpenAI embeddings and answers         |
| `CHAT_MODEL`  | `gpt-4o-mini`  | Model used for answers                        |
| `MIN_SCORE`   | `0.2`          | Similarity below this is treated as no match  |
| `DATA_DIR`    | `data`         | Where the vector store is saved               |

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Where I'd take it next

- Swap the NumPy store for pgvector once documents grow past a few hundred thousand chunks
- OCR for scanned PDFs
- Streaming answers and a small chat UI
- Per-user document collections and auth
