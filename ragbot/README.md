# Local RAG Chatbot (Python + FAISS + Ollama)

A simple Retrieval Augmented Generation chatbot that answers questions from local documents in `./data`.

## Features
- Reads `.txt` and `.md` files (plus `.pdf` support via `pypdf`)
- Chunks documents with overlap and stores metadata (`filename`, `chunk_id`)
- Embeds chunks with `sentence-transformers`
- Stores vectors in local FAISS index at `./index`
- Persists index and skips re-embedding when docs are unchanged
- Uses local Ollama model for answer generation
- CLI commands:
  - `/reindex` rebuild index
  - `/sources` show last retrieved snippets
  - `/exit` quit

## Project Structure

```text
ragbot/
  app.py
  ingest.py
  rag.py
  requirements.txt
  README.md

data/
  sample.txt

index/
  (generated at runtime)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r ragbot/requirements.txt
```

Install Ollama (one-time):
- macOS/Linux: https://ollama.com/download

Pull a model (default is `llama3`):

```bash
ollama pull llama3
```

You can also use `mistral`:

```bash
ollama pull mistral
```

## Run

```bash
python ragbot/app.py
```

Exact steps requested:

```bash
python -m venv .venv
pip install -r requirements.txt
ollama pull <model>
python ragbot/app.py
```

These commands work from the project root because `requirements.txt` forwards to `ragbot/requirements.txt`.

## Usage

- Put documents in `./data`
- Start chat and ask questions
- Bot retrieves top `k=4` chunks and answers only from retrieved context
- If missing, it should return:
  - `I don't know based on the provided documents.`

Example commands inside chat:
- `/sources`
- `/reindex`
- `/exit`

## Configuration

CLI args:

```bash
python ragbot/app.py --data-dir ./data --index-dir ./index --top-k 4 --ollama-model llama3
```

Environment variables:
- `OLLAMA_MODEL` (default: `llama3`)
- `EMBEDDING_MODEL` (default: `sentence-transformers/all-MiniLM-L6-v2`)

## Notes
- Ensure Ollama server is running locally at `http://localhost:11434`.
- If no docs are found in `./data`, initialization will fail with a clear error.
- PDF support is included through `pypdf`.
