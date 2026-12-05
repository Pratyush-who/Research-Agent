"""LangGraph state definition and structured item schemas."""

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field


class SubtaskItem(BaseModel):
    """A single decomposed research sub-question."""

    id: str = ""
    title: str
    search_query: str
    rationale: str = ""
    success_criteria: str = ""
    status: Literal["pending", "in_progress", "completed", "failed"] = "pending"
    summary: str | None = None


class EvidenceItem(BaseModel):
    """Retrieved RAG passage supporting or informing a subtask."""

    subtask_title: str
    source_id: str
    url: str
    title: str
    excerpt: str
    similarity: float = 0.0


class ClaimItem(BaseModel):
    """A factual claim extracted and verified against collected sources."""

    statement: str
    verification_status: Literal["verified", "conflicting", "unsupported"]
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_sources: list[dict[str, str]] = Field(default_factory=list)
    conflicting_details: str | None = None


class CitationItem(BaseModel):
    """Numbered reference entry used in the final report."""

    index: int
    url: str
    title: str


class ResearchState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes."""

    session_id: str
    topic: str
    status: str
    subtasks: list[dict[str, Any]]
    evidence: Annotated[list[dict[str, Any]], operator.add]
    claims: list[dict[str, Any]]
    verification_followups_done: int
    followup_queries: list[str]
    report_title: str
    report_markdown: str
    citations: list[dict[str, Any]]
    error: str | None
