"""Pydantic request and response schemas for the FastAPI endpoints."""

from datetime import datetime
from typing import Any
import uuid

from pydantic import BaseModel, Field


class CreateResearchRequest(BaseModel):
    """Payload to start a new research session."""

    topic: str = Field(..., min_length=5, max_length=1000)
    stream: bool = Field(
        default=False,
        description="If true, stream progress via Server-Sent Events (SSE)",
    )


class CreateResearchResponse(BaseModel):
    """Response returned when a background research job is queued."""

    session_id: uuid.UUID
    status: str
    topic: str


class SubtaskResponse(BaseModel):
    """Serialized research subtask."""

    id: uuid.UUID
    title: str
    search_query: str
    status: str
    summary: str | None = None


class ClaimResponse(BaseModel):
    """Serialized verified/flagged claim."""

    id: uuid.UUID
    statement: str
    verification_status: str
    confidence: float
    supporting_sources: list[dict[str, Any]]
    conflicting_details: str | None = None


class ReportResponse(BaseModel):
    """Serialized final Markdown report."""

    title: str
    markdown_content: str
    citations: list[dict[str, Any]]


class ResearchSessionResponse(BaseModel):
    """Full state of a research session including subtasks, claims, and report."""

    session_id: uuid.UUID
    topic: str
    status: str
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    subtasks: list[SubtaskResponse] = Field(default_factory=list)
    claims: list[ClaimResponse] = Field(default_factory=list)
    report: ReportResponse | None = None


class FollowUpRequest(BaseModel):
    """Follow-up question about a completed research session."""

    question: str = Field(..., min_length=2, max_length=2000)


class FollowUpResponse(BaseModel):
    """Grounded follow-up answer with citations."""

    session_id: uuid.UUID
    answer: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
