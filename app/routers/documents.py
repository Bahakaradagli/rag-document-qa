from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.core.database import get_db
from app.core.config import settings
from app.models.models import Document, DocumentChunk
from app.schemas.schemas import DocumentResponse, ChunkResponse
from app.services.rag_service import RagService

router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    collection: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    q = select(Document)
    if collection:
        q = q.where(Document.collection == collection)
    result = await db.execute(q.order_by(Document.created_at.desc()))
    return result.scalars().all()


@router.get("/{doc_id}", response_model=DocumentResponse)
async def get_document(doc_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Document).where(Document.id == doc_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


@router.post("", response_model=DocumentResponse, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    title: str = Form(...),
    collection: str | None = Form(default=None),
    uploaded_by: str | None = Form(default=None),
    db: AsyncSession = Depends(get_db),
):
    """Upload and ingest a document (PDF, DOCX, TXT). Chunking and embedding happen synchronously."""
    content = await file.read()
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_file_size_mb}MB limit")

    ext = (file.filename or "").rsplit(".", 1)[-1].lower()
    if ext not in ("pdf", "docx", "doc", "txt"):
        raise HTTPException(status_code=400, detail="Supported formats: pdf, docx, txt")

    return await RagService(db).ingest(content, file.filename or "upload", title, collection, uploaded_by)


@router.get("/{doc_id}/chunks", response_model=list[ChunkResponse])
async def get_chunks(doc_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(DocumentChunk)
        .where(DocumentChunk.document_id == doc_id)
        .order_by(DocumentChunk.chunk_index)
    )
    return result.scalars().all()


@router.delete("/{doc_id}", status_code=204)
async def delete_document(doc_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Document).where(Document.id == doc_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    await db.delete(doc)
    await db.commit()
