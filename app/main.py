from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.routers import documents, qa
from app.core.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title=settings.app_name,
    description=(
        "Upload PDF/DOCX/TXT documents, chunk and embed them with OpenAI embeddings, "
        "store in PostgreSQL pgvector, and ask natural-language questions with source attribution."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(documents.router)
app.include_router(qa.router)


@app.get("/health")
async def health():
    return {"status": "ok", "service": settings.app_name}
