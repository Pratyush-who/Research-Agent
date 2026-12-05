"""pgvector semantic search helpers for RAG retrieval."""

from dataclasses import dataclass
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Source, SourceChunk


@dataclass(slots=True)
class RetrievedChunk:
    """A source chunk paired with its source metadata and similarity score."""

    chunk_id: uuid.UUID
    source_id: uuid.UUID
    url: str
    title: str | None
    content: str
    similarity: float


async def search_similar_chunks(
    db: AsyncSession,
    session_id: uuid.UUID,
    query_embedding: list[float],
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Return top-k most semantically similar chunks for a given research session."""
    distance_expr = SourceChunk.embedding.cosine_distance(query_embedding)
    stmt = (
        select(
            SourceChunk.id,
            SourceChunk.source_id,
            Source.url,
            Source.title,
            SourceChunk.content,
            (1.0 - distance_expr).label("similarity"),
        )
        .join(Source, SourceChunk.source_id == Source.id)
        .where(SourceChunk.session_id == session_id)
        .order_by(distance_expr.asc())
        .limit(top_k)
    )
    result = await db.execute(stmt)
    return [
        RetrievedChunk(
            chunk_id=row.id,
            source_id=row.source_id,
            url=row.url,
            title=row.title,
            content=row.content,
            similarity=float(row.similarity),
        )
        for row in result.all()
    ]
