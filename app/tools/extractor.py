"""Async web page fetcher, text extractor, chunker, and pgvector ingester."""

from dataclasses import dataclass
import logging
import re
import uuid

from bs4 import BeautifulSoup
import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
import trafilatura

from app.db.models import Source, SourceChunk
from app.tools.llm import LLMClient

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; AutonomousResearchAgent/0.1; "
        "+https://example.com/bot)"
    )
}


@dataclass(slots=True)
class ExtractedPage:
    """Cleaned web page content and metadata."""

    url: str
    title: str
    content: str


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph/sentence boundaries."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)

    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            # Try breaking at a newline or space near the end of the window
            break_pos = cleaned.rfind("\n", start + step // 2, end)
            if break_pos == -1:
                break_pos = cleaned.rfind(" ", start + step // 2, end)
            if break_pos > start:
                end = break_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(cleaned):
            break
        start = max(start + 1, end - chunk_overlap)

    return chunks


def _extract_title_and_fallback_text(html: str) -> tuple[str, str]:
    """Extract page title and fallback body text using BeautifulSoup."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    return title, text


async def fetch_and_extract(
    url: str,
    timeout: float = 15.0,
    max_chars: int = 50_000,
) -> ExtractedPage | None:
    """Fetch a URL asynchronously and extract its main readable text."""
    try:
        async with httpx.AsyncClient(
            headers=DEFAULT_HEADERS,
            follow_redirects=True,
            timeout=timeout,
        ) as client:
            response = await client.get(url)
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if "text/html" not in content_type and "text/plain" not in content_type:
                logger.info("Skipping non-text content-type %r at %s", content_type, url)
                return None
            html = response.text
    except Exception as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        return None

    title, fallback_text = _extract_title_and_fallback_text(html)
    extracted = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
    )
    body = (extracted or fallback_text).strip()
    if not body:
        return None

    return ExtractedPage(
        url=url,
        title=title or url,
        content=body[:max_chars],
    )


async def ingest_url(
    db: AsyncSession,
    session_id: uuid.UUID,
    url: str,
    llm_client: LLMClient,
    subtask_id: uuid.UUID | None = None,
    fallback_title: str | None = None,
    fallback_content: str | None = None,
) -> Source | None:
    """Fetch, extract, chunk, embed, and store a web source in PostgreSQL/pgvector."""
    existing_stmt = select(Source).where(
        Source.session_id == session_id,
        Source.url == url,
    )
    existing = (await db.execute(existing_stmt)).scalar_one_or_none()
    if existing is not None:
        return existing

    page = await fetch_and_extract(url)
    title = page.title if page else (fallback_title or url)
    content = page.content if page else (fallback_content or "").strip()
    if not content:
        return None

    chunks = chunk_text(content)
    if not chunks:
        return None

    embeddings = await llm_client.embed_texts(chunks)

    source = Source(
        session_id=session_id,
        subtask_id=subtask_id,
        url=url,
        title=title,
        content=content,
    )
    db.add(source)
    await db.flush()

    for idx, (chunk_str, vector) in enumerate(zip(chunks, embeddings)):
        db.add(
            SourceChunk(
                session_id=session_id,
                source_id=source.id,
                chunk_index=idx,
                content=chunk_str,
                embedding=vector,
            )
        )

    await db.commit()
    await db.refresh(source)
    return source
