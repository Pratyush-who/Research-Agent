"""FastAPI routes for starting research, polling results, and follow-up Q&A."""

import json
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.schemas import (
    ClaimResponse,
    CreateResearchRequest,
    CreateResearchResponse,
    FollowUpRequest,
    FollowUpResponse,
    ReportResponse,
    ResearchSessionResponse,
    SubtaskResponse,
)
from app.db.models import ChatMessage, ResearchSession
from app.db.session import get_db
from app.db.vector_store import search_similar_chunks
from app.graph.workflow import execute_research_session, stream_research_session
from app.tools.llm import LLMClient, get_llm_client

router = APIRouter(prefix="/research", tags=["research"])

FOLLOWUP_SYSTEM_PROMPT = """You are a research assistant answering follow-up questions about a completed research report.
Answer using ONLY the provided report, retrieved source chunks, and conversation history.
Cite relevant sources using inline numbered references [1], [2], etc. matching the provided source list.
If the evidence does not contain the answer, state that clearly instead of guessing."""


@router.post(
    "",
    response_model=CreateResearchResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_research(
    payload: CreateResearchRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """Start an autonomous research job (background or SSE stream)."""
    session = ResearchSession(topic=payload.topic, status="planning")
    db.add(session)
    await db.commit()
    await db.refresh(session)

    if payload.stream:
        async def _event_stream():
            yield (
                f"data: {json.dumps({'event': 'session_created', 'session_id': str(session.id)})}\n\n"
            )
            async for update in stream_research_session(session.id, payload.topic):
                yield f"data: {json.dumps(update, default=str)}\n\n"
            yield f"data: {json.dumps({'event': 'completed', 'session_id': str(session.id)})}\n\n"

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    background_tasks.add_task(execute_research_session, session.id, payload.topic)
    return CreateResearchResponse(
        session_id=session.id,
        status=session.status,
        topic=session.topic,
    )


@router.get("/{session_id}", response_model=ResearchSessionResponse)
async def get_research_session(
    session_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> ResearchSessionResponse:
    """Return current status, subtasks, verified claims, and final report."""
    stmt = (
        select(ResearchSession)
        .options(
            selectinload(ResearchSession.subtasks),
            selectinload(ResearchSession.claims),
            selectinload(ResearchSession.report),
        )
        .where(ResearchSession.id == session_id)
    )
    session = (await db.execute(stmt)).scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Research session not found.",
        )

    ordered_subtasks = sorted(session.subtasks, key=lambda s: s.order_index)
    return ResearchSessionResponse(
        session_id=session.id,
        topic=session.topic,
        status=session.status,
        error_message=session.error_message,
        created_at=session.created_at,
        updated_at=session.updated_at,
        subtasks=[
            SubtaskResponse(
                id=s.id,
                title=s.title,
                search_query=s.search_query,
                status=s.status,
                summary=s.summary,
            )
            for s in ordered_subtasks
        ],
        claims=[
            ClaimResponse(
                id=c.id,
                statement=c.statement,
                verification_status=c.verification_status,
                confidence=c.confidence,
                supporting_sources=c.supporting_sources,
                conflicting_details=c.conflicting_details,
            )
            for c in session.claims
        ],
        report=(
            ReportResponse(
                title=session.report.title,
                markdown_content=session.report.markdown_content,
                citations=session.report.citations,
            )
            if session.report
            else None
        ),
    )


@router.post("/{session_id}/ask", response_model=FollowUpResponse)
async def ask_followup(
    session_id: uuid.UUID,
    payload: FollowUpRequest,
    db: AsyncSession = Depends(get_db),
    llm_client: LLMClient = Depends(get_llm_client),
) -> FollowUpResponse:
    """Answer a follow-up question using the report, pgvector RAG, and chat memory."""
    stmt = (
        select(ResearchSession)
        .options(
            selectinload(ResearchSession.report),
            selectinload(ResearchSession.chat_messages),
        )
        .where(ResearchSession.id == session_id)
    )
    session = (await db.execute(stmt)).scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Research session not found.",
        )
    if session.report is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Research report is not ready yet (current status: {session.status}).",
        )

    query_vec = await llm_client.embed_text(payload.question)
    chunks = await search_similar_chunks(
        db=db,
        session_id=session_id,
        query_embedding=query_vec,
        top_k=5,
    )

    citations_list: list[dict] = []
    seen_urls: dict[str, int] = {}
    chunk_blocks: list[str] = []
    for chunk in chunks:
        if chunk.url not in seen_urls:
            idx = len(citations_list) + 1
            seen_urls[chunk.url] = idx
            citations_list.append(
                {"index": idx, "url": chunk.url, "title": chunk.title or chunk.url}
            )
        idx = seen_urls[chunk.url]
        chunk_blocks.append(f"[{idx}] {chunk.title or chunk.url} ({chunk.url}):\n{chunk.content}")

    history = sorted(session.chat_messages, key=lambda m: m.created_at)[-8:]
    history_text = "\n".join(f"{m.role.upper()}: {m.content}" for m in history)

    user_prompt = (
        f"Research Topic: {session.topic}\n\n"
        f"Report Excerpt:\n{session.report.markdown_content[:6000]}\n\n"
        f"Retrieved Source Passages:\n{chr(10).join(chunk_blocks) or 'None'}\n\n"
        f"Conversation History:\n{history_text or 'None'}\n\n"
        f"Follow-up Question: {payload.question}"
    )

    answer = await llm_client.generate_text(
        system_prompt=FOLLOWUP_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.2,
    )

    db.add(ChatMessage(session_id=session_id, role="user", content=payload.question))
    db.add(
        ChatMessage(
            session_id=session_id,
            role="assistant",
            content=answer,
            citations=citations_list,
        )
    )
    await db.commit()

    return FollowUpResponse(
        session_id=session_id,
        answer=answer,
        citations=citations_list,
    )
