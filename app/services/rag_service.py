import time
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, text
from fastapi import HTTPException
from openai import AsyncOpenAI
from app.core.config import settings
from app.models.models import Document, DocumentChunk, QASession, DocumentStatus
from app.schemas.schemas import AskRequest, AskResponse, SourceChunk
from app.services import embedding_service
from app.services.document_processor import extract_text, chunk_text, count_tokens
import logging

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise enterprise document assistant.
Answer the user's question using ONLY the provided document excerpts.
If the answer cannot be found in the excerpts, say so clearly.
Be concise and cite the source chunk indices when relevant."""


class RagService:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def ingest(self, file_bytes: bytes, filename: str, title: str,
                     collection: str | None, uploaded_by: str | None) -> Document:
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "txt"

        doc = Document(
            title=title,
            filename=filename,
            file_type=ext,
            file_size_bytes=len(file_bytes),
            status=DocumentStatus.PROCESSING,
            collection=collection,
            uploaded_by=uploaded_by,
        )
        self.db.add(doc)
        await self.db.commit()
        await self.db.refresh(doc)

        try:
            raw_text = extract_text(file_bytes, ext)
            chunks = chunk_text(raw_text)

            if not chunks:
                raise ValueError("No extractable text found in document.")

            embeddings = await embedding_service.embed_texts(chunks)

            for idx, (chunk_text_str, embedding) in enumerate(zip(chunks, embeddings)):
                chunk = DocumentChunk(
                    document_id=doc.id,
                    chunk_index=idx,
                    content=chunk_text_str,
                    token_count=count_tokens(chunk_text_str),
                    embedding=embedding,
                )
                self.db.add(chunk)

            doc.status = DocumentStatus.READY
            doc.total_chunks = len(chunks)
            await self.db.commit()
            await self.db.refresh(doc)
            logger.info("Ingested document %d — %d chunks", doc.id, len(chunks))

        except Exception as e:
            doc.status = DocumentStatus.FAILED
            doc.error_message = str(e)
            await self.db.commit()
            logger.error("Failed to ingest document %d: %s", doc.id, e)

        return doc

    async def ask(self, request: AskRequest) -> AskResponse:
        start_ms = int(time.time() * 1000)

        query_embedding = await embedding_service.embed_query(request.question)

        # Vector similarity search using pgvector
        filters = []
        params: dict = {"embedding": str(query_embedding), "top_k": request.top_k}

        if request.document_id:
            filters.append("dc.document_id = :doc_id")
            params["doc_id"] = request.document_id
        if request.collection:
            filters.append("d.collection = :collection")
            params["collection"] = request.collection

        where_clause = ("WHERE " + " AND ".join(filters)) if filters else ""

        sql = text(f"""
            SELECT dc.id, dc.document_id, dc.chunk_index, dc.content,
                   d.title,
                   1 - (dc.embedding <=> :embedding::vector) AS similarity
            FROM document_chunks dc
            JOIN documents d ON d.id = dc.document_id
            {where_clause}
            ORDER BY dc.embedding <=> :embedding::vector
            LIMIT :top_k
        """)

        result = await self.db.execute(sql, params)
        rows = result.fetchall()

        if not rows:
            raise HTTPException(status_code=404, detail="No relevant chunks found. Check document_id or collection.")

        sources = [
            SourceChunk(
                chunk_id=r.id,
                document_title=r.title,
                chunk_index=r.chunk_index,
                content=r.content,
                similarity_score=round(float(r.similarity), 4),
            )
            for r in rows
        ]

        context = "\n\n".join(
            f"[Chunk {s.chunk_index} from '{s.document_title}']:\n{s.content}"
            for s in sources
        )

        client = embedding_service.get_client()
        chat_response = await client.chat.completions.create(
            model=settings.chat_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Document excerpts:\n{context}\n\nQuestion: {request.question}"},
            ],
            temperature=0.2,
        )

        answer = chat_response.choices[0].message.content
        latency = int(time.time() * 1000) - start_ms

        session = QASession(
            document_id=request.document_id,
            collection=request.collection,
            question=request.question,
            answer=answer,
            source_chunk_ids=",".join(str(s.chunk_id) for s in sources),
            model_used=settings.chat_model,
            prompt_tokens=chat_response.usage.prompt_tokens if chat_response.usage else None,
            completion_tokens=chat_response.usage.completion_tokens if chat_response.usage else None,
            latency_ms=latency,
            asked_by=request.asked_by,
        )
        self.db.add(session)
        await self.db.commit()

        return AskResponse(
            question=request.question,
            answer=answer,
            sources=sources,
            model_used=settings.chat_model,
            prompt_tokens=chat_response.usage.prompt_tokens if chat_response.usage else None,
            completion_tokens=chat_response.usage.completion_tokens if chat_response.usage else None,
            latency_ms=latency,
        )
