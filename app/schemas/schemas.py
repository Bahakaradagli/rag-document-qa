from datetime import datetime
from pydantic import BaseModel, Field
from app.models.models import DocumentStatus


class DocumentResponse(BaseModel):
    id: int
    title: str
    filename: str
    file_type: str
    file_size_bytes: int | None
    status: DocumentStatus
    total_chunks: int | None
    collection: str | None
    uploaded_by: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


class ChunkResponse(BaseModel):
    id: int
    document_id: int
    chunk_index: int
    content: str
    token_count: int | None

    model_config = {"from_attributes": True}


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    document_id: int | None = None
    collection: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    asked_by: str | None = None


class SourceChunk(BaseModel):
    chunk_id: int
    document_title: str
    chunk_index: int
    content: str
    similarity_score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceChunk]
    model_used: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: int


class QASessionResponse(BaseModel):
    id: int
    document_id: int | None
    collection: str | None
    question: str
    answer: str
    model_used: str | None
    latency_ms: int | None
    asked_by: str | None
    created_at: datetime

    model_config = {"from_attributes": True}
