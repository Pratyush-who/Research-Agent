"""Planner node: decomposes a research topic into 4-6 targeted subtasks."""

import logging
from typing import Any
import uuid

from pydantic import BaseModel, Field
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import ResearchSession, Subtask
from app.graph.state import ResearchState, SubtaskItem
from app.tools.llm import LLMClient, get_llm_client

logger = logging.getLogger(__name__)

PLANNER_SYSTEM_PROMPT = """You are a senior research planner.
Given a user research topic, decompose it into 4 to 6 targeted, non-overlapping subtasks.

Rules for each subtask:
1. Title: concise and distinct (covers a specific angle such as market demand, salaries, hiring companies, ecosystem/trends, or regional differences).
2. Search query: a concrete, high-signal web search query (include year/geography if relevant).
3. Rationale: why this angle is essential to answer the main topic thoroughly.
4. Success criteria: what concrete facts, metrics, or comparisons must be found to consider this subtask answered.

Avoid redundant or overly broad subtasks."""


class PlannedSubtask(BaseModel):
    """Structured output schema for a single planned subtask."""

    title: str = Field(description="Short, distinct subtask title")
    search_query: str = Field(description="Focused web search query")
    rationale: str = Field(description="Why this subtask matters")
    success_criteria: str = Field(description="What evidence satisfies this subtask")


class ResearchPlan(BaseModel):
    """Structured output schema for the full research plan."""

    subtasks: list[PlannedSubtask] = Field(
        min_length=4,
        max_length=6,
        description="4 to 6 non-overlapping research subtasks",
    )


async def planner_node(
    state: ResearchState,
    llm_client: LLMClient | None = None,
    db: AsyncSession | None = None,
) -> dict[str, Any]:
    """Break the research topic into 4-6 subtasks and optionally persist them."""
    settings = get_settings()
    client = llm_client or get_llm_client()
    topic = state["topic"]

    logger.info("Planning subtasks for topic: %s", topic)
    plan = await client.generate_structured(
        system_prompt=PLANNER_SYSTEM_PROMPT,
        user_prompt=f"Research topic: {topic}",
        schema=ResearchPlan,
        temperature=0.1,
    )

    capped = plan.subtasks[: settings.max_subtasks]
    subtask_dicts: list[dict[str, Any]] = []

    session_uuid: uuid.UUID | None = None
    if state.get("session_id"):
        try:
            session_uuid = uuid.UUID(str(state["session_id"]))
        except ValueError:
            session_uuid = None

    for idx, item in enumerate(capped):
        subtask_id = uuid.uuid4()
        subtask_item = SubtaskItem(
            id=str(subtask_id),
            title=item.title,
            search_query=item.search_query,
            rationale=item.rationale,
            success_criteria=item.success_criteria,
            status="pending",
        )
        subtask_dicts.append(subtask_item.model_dump())

        if db is not None and session_uuid is not None:
            db.add(
                Subtask(
                    id=subtask_id,
                    session_id=session_uuid,
                    title=item.title,
                    search_query=item.search_query,
                    rationale=f"{item.rationale}\nSuccess criteria: {item.success_criteria}",
                    status="pending",
                    order_index=idx,
                )
            )

    if db is not None and session_uuid is not None:
        await db.execute(
            update(ResearchSession)
            .where(ResearchSession.id == session_uuid)
            .values(status="researching")
        )
        await db.commit()

    return {
        "subtasks": subtask_dicts,
        "status": "researching",
    }
