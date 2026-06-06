# RAG Document Q&A Service

A production-grade Retrieval-Augmented Generation (RAG) API — upload PDF/DOCX/TXT documents, chunk and embed them with OpenAI embeddings, store vectors in PostgreSQL with pgvector, and ask natural-language questions with source-attributed answers. Built with Python 3.12, FastAPI, async SQLAlchemy, pgvector, and Docker.

## Business Problem

Enterprise teams need to query large internal document repositories (policy docs, contracts, technical manuals, SOPs) using natural language without manually reading hundreds of pages. This service implements the full RAG pipeline: ingestion → chunking → embedding → vector storage → semantic retrieval → LLM answer generation with citations.

## RAG Pipeline

```
Upload PDF/DOCX/TXT
        ↓
   Extract Text
  (pypdf / python-docx)
        ↓
  Chunk Text (500 words, 50 overlap)
        ↓
  Embed Chunks (OpenAI text-embedding-3-small)
        ↓
  Store in pgvector (cosine similarity index)
        ↓
  Query: embed question → cosine search → top-K chunks
        ↓
  LLM (GPT-4o-mini): system prompt + chunks + question → answer
        ↓
  Return answer + source chunks + token usage + latency
```

## Tech Stack

- **Python 3.12** + **FastAPI**
- **OpenAI SDK** (embeddings + chat — swappable with Ollama for local models)
- **pgvector** — PostgreSQL vector extension with IVFFlat cosine index
- **SQLAlchemy 2.0 async** + **asyncpg**
- **pypdf** + **python-docx** for document parsing
- **tiktoken** for token counting
- **Alembic** migrations
- **Docker** & **Docker Compose** (uses `pgvector/pgvector:pg16` image)

## Features

- PDF, DOCX, and TXT ingestion
- Configurable chunk size and overlap
- Batch embedding with OpenAI (100 texts/batch)
- `pgvector` IVFFlat cosine similarity index for fast retrieval
- Collection-based multi-document grouping
- Per-question source attribution (chunk index + similarity score)
- Q&A session history with token usage and latency tracking
- File size validation (default 20MB limit)
- Compatible with any OpenAI-compatible API (set `OPENAI_BASE_URL` for Ollama/Mistral)

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/documents` | Upload & ingest document |
| GET | `/api/v1/documents` | List documents (filter by collection) |
| GET | `/api/v1/documents/{id}/chunks` | View document chunks |
| DELETE | `/api/v1/documents/{id}` | Delete document + chunks |
| POST | `/api/v1/qa/ask` | Ask a question (RAG pipeline) |
| GET | `/api/v1/qa/history` | Q&A session history |

## Running Locally

```bash
# Set your OpenAI API key
export OPENAI_API_KEY=sk-...

docker-compose up --build
# Docs: http://localhost:8000/docs
```

## Example Ask Request

```json
{
  "question": "What are the payment terms in the contract?",
  "collection": "legal-contracts",
  "top_k": 5
}
```

## Design Patterns

- **Pipeline Pattern** — extract → chunk → embed → store as discrete stages
- **Repository Pattern** — async SQLAlchemy session abstraction
- **Strategy Pattern** — swappable LLM provider via `OPENAI_BASE_URL`
- **Dependency Injection** — FastAPI `Depends()` for DB sessions
