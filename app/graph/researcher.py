"""Researcher node: executes web searches, ingests pages into pgvector, and retrieves RAG evidence."""

import logging
from typing import Any
import uuid

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ResearchSession, Subtask
from app.db.vector_store import search_similar_chunks
from app.graph.state import EvidenceItem, ResearchState
from app.tools.extractor import ingest_url
from app.tools.llm import LLMClient, get_llm_client
from app.tools.search import WebSearchTool

logger = logging.getLogger(__name__)

SUBTASK_SUMMARY_PROMPT = """You are a research analyst.
Summarize the key factual findings for the subtask below using ONLY the provided source excerpts.
Include specific numbers, dates, and comparisons where present. Keep it concise (3-5 bullet points)."""


async def _research_query(
    *,
    query: str,
    label: str,
    session_uuid: uuid.UUID | None,
    subtask_uuid: uuid.UUID | None,
    client: LLMClient,
    search_tool: WebSearchTool,
    db: AsyncSession | None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Search, ingest URLs into pgvector, and retrieve top-k semantic chunks."""
    results = await search_tool.search(query)
    if not results:
        return []

    if db is not None and session_uuid is not None:
        for res in results:
            try:
                await ingest_url(
                    db=db,
                    session_id=session_uuid,
                    url=res.url,
                    llm_client=client,
                    subtask_id=subtask_uuid,
                    fallback_title=res.title,
                    fallback_content=res.raw_content or res.snippet,
                )
            except Exception as exc:
                logger.warning("Failed to ingest %s: %s", res.url, exc)

        query_vec = await client.embed_text(f"{label}: {query}")
        chunks = await search_similar_chunks(
            db=db,
            session_id=session_uuid,
            query_embedding=query_vec,
            top_k=top_k,
        )
        return [
            EvidenceItem(
                subtask_title=label,
                source_id=str(chunk.source_id),
                url=chunk.url,
                title=chunk.title or chunk.url,
                excerpt=chunk.content,
                similarity=chunk.similarity,
            ).model_dump()
            for chunk in chunks
        ]

    # Fallback when running without a database session (e.g. unit tests)
    return [
        EvidenceItem(
            subtask_title=label,
            source_id=res.url,
            url=res.url,
            title=res.title or res.url,
            excerpt=res.raw_content or res.snippet,
            similarity=res.score,
        ).model_dump()
        for res in results
        if res.snippet or res.raw_content
    ]


async def researcher_node(
    state: ResearchState,
    llm_client: LLMClient | None = None,
    search_tool: WebSearchTool | None = None,
    db: AsyncSession | None = None,
) -> dict[str, Any]:
    """Run web search + pgvector ingestion + semantic retrieval for pending subtasks."""
    client = llm_client or get_llm_client()
    search = search_tool or WebSearchTool()

    session_uuid: uuid.UUID | None = None
    if state.get("session_id"):
        try:
            session_uuid = uuid.UUID(str(state["session_id"]))
        except ValueError:
            session_uuid = None

    updated_subtasks: list[dict[str, Any]] = []
    collected_evidence: list[dict[str, Any]] = []

    for raw_subtask in state.get("subtasks", []):
        subtask = dict(raw_subtask)
        if subtask.get("status") != "pending":
            updated_subtasks.append(subtask)
            continue

        subtask_uuid: uuid.UUID | None = None
        if subtask.get("id"):
            try:
                subtask_uuid = uuid.UUID(str(subtask["id"]))
            except ValueError:
                subtask_uuid = None

        try:
            evidence_items = await _research_query(
                query=subtask["search_query"],
                label=subtask["title"],
                session_uuid=session_uuid,
                subtask_uuid=subtask_uuid,
                client=client,
                search_tool=search,
                db=db,
            )
            collected_evidence.extend(evidence_items)

            if evidence_items:
                excerpts_text = "\n\n".join(
                    f"[{item['title']}]({item['url']}): {item['excerpt']}"
                    for item in evidence_items
                )
                subtask["summary"] = await client.generate_text(
                    system_prompt=SUBTASK_SUMMARY_PROMPT,
                    user_prompt=f"Subtask: {subtask['title']}\n\nEvidence:\n{excerpts_text}",
                )
            else:
                subtask["summary"] = "No relevant evidence found."

            subtask["status"] = "completed"
        except Exception as exc:
            logger.exception("Research failed for subtask %r: %s", subtask.get("title"), exc)
            subtask["status"] = "failed"
            subtask["summary"] = f"Research failed: {exc}"

        if db is not None and subtask_uuid is not None:
            await db.execute(
                update(Subtask)
                .where(Subtask.id == subtask_uuid)
                .values(status=subtask["status"], summary=subtask["summary"])
            )

        updated_subtasks.append(subtask)

    # Execute any targeted follow-up queries requested by the Verifier
    for query in state.get("followup_queries") or []:
        try:
            followup_evidence = await _research_query(
                query=query,
                label=f"Verification follow-up: {query}",
                session_uuid=session_uuid,
                subtask_uuid=None,
                client=client,
                search_tool=search,
                db=db,
            )
            collected_evidence.extend(followup_evidence)
        except Exception as exc:
            logger.warning("Follow-up search failed for %r: %s", query, exc)

    if db is not None and session_uuid is not None:
        await db.execute(
            update(ResearchSession)
            .where(ResearchSession.id == session_uuid)
            .values(status="verifying")
        )
        await db.commit()

    return {
        "subtasks": updated_subtasks,
        "evidence": collected_evidence,
        "followup_queries": [],
        "status": "verifying",
    }
