from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.core.database import get_db
from app.models.models import QASession
from app.schemas.schemas import AskRequest, AskResponse, QASessionResponse
from app.services.rag_service import RagService

router = APIRouter(prefix="/api/v1/qa", tags=["Q&A"])


@router.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest, db: AsyncSession = Depends(get_db)):
    """
    Ask a question against a document or collection.
    Performs semantic search + LLM answer generation with source attribution.
    """
    return await RagService(db).ask(request)


@router.get("/history", response_model=list[QASessionResponse])
async def get_history(
    document_id: int | None = None,
    collection: str | None = None,
    limit: int = Query(default=50, le=200),
    db: AsyncSession = Depends(get_db),
):
    """Retrieve Q&A session history."""
    q = select(QASession).order_by(QASession.created_at.desc()).limit(limit)
    if document_id:
        q = q.where(QASession.document_id == document_id)
    if collection:
        q = q.where(QASession.collection == collection)
    result = await db.execute(q)
    return result.scalars().all()
