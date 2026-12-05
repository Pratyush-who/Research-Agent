"""Verifier node: extracts claims, cross-checks sources, and flags conflicts/gaps."""

import logging
from typing import Any, Literal
import uuid

from pydantic import BaseModel, Field
from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import Claim, ResearchSession
from app.graph.state import ClaimItem, ResearchState
from app.tools.llm import LLMClient, get_llm_client

logger = logging.getLogger(__name__)

VERIFIER_SYSTEM_PROMPT = """You are a rigorous fact-checking and verification analyst.
Given the research topic, subtask summaries, and retrieved source excerpts:

1. Extract the key factual claims relevant to the topic.
2. Cross-check each claim across the provided source URLs:
   - "verified": corroborated by 2+ independent sources, or directly backed by strong primary data.
   - "conflicting": two or more sources report contradictory figures, dates, or conclusions. In `conflicting_details`, explicitly compare what each source says.
   - "unsupported": stated by only a single uncorroborated source, speculative, or lacking concrete evidence in the excerpts.
3. Assign a confidence score between 0.0 and 1.0.
4. Only if a critical gap or unresolved conflict remains that a single focused search could resolve, provide one `followup_query`; otherwise leave `followup_query` as null."""


class ExtractedClaim(BaseModel):
    """Structured output for a single verified/flagged claim."""

    statement: str = Field(description="Concise factual claim statement")
    verification_status: Literal["verified", "conflicting", "unsupported"]
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_urls: list[str] = Field(
        default_factory=list,
        description="Source URLs from the evidence that mention or support this claim",
    )
    conflicting_details: str | None = Field(
        default=None,
        description="Comparison of conflicting figures/statements across sources, if any",
    )


class VerificationResult(BaseModel):
    """Structured output from the Verifier node."""

    claims: list[ExtractedClaim] = Field(default_factory=list)
    followup_query: str | None = Field(
        default=None,
        description="Optional single targeted search query if critical gaps remain",
    )


def should_continue_after_verification(state: ResearchState) -> str:
    """Route to researcher for a targeted follow-up search, or proceed to synthesizer."""
    if state.get("followup_queries"):
        return "researcher"
    return "synthesizer"


async def verifier_node(
    state: ResearchState,
    llm_client: LLMClient | None = None,
    db: AsyncSession | None = None,
) -> dict[str, Any]:
    """Extract and cross-check claims across gathered evidence."""
    settings = get_settings()
    client = llm_client or get_llm_client()
    evidence = state.get("evidence", [])
    subtasks = state.get("subtasks", [])
    followups_done = state.get("verification_followups_done", 0)

    url_to_title: dict[str, str] = {}
    evidence_blocks: list[str] = []
    for idx, item in enumerate(evidence[:30], start=1):
        url = item.get("url", "")
        title = item.get("title", url)
        if url:
            url_to_title[url] = title
        evidence_blocks.append(
            f"[Evidence {idx}] Subtask: {item.get('subtask_title', '')}\n"
            f"Title: {title}\nURL: {url}\nExcerpt: {item.get('excerpt', '')}"
        )

    subtask_blocks = [
        f"- {st.get('title', '')}: {st.get('summary', '')}"
        for st in subtasks
        if st.get("summary")
    ]

    user_prompt = (
        f"Research Topic: {state['topic']}\n\n"
        f"Subtask Summaries:\n{chr(10).join(subtask_blocks) or 'None'}\n\n"
        f"Retrieved Evidence:\n{chr(10).join(evidence_blocks) or 'No evidence gathered.'}"
    )

    result = await client.generate_structured(
        system_prompt=VERIFIER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=VerificationResult,
        temperature=0.0,
    )

    claim_dicts: list[dict[str, Any]] = []
    for c in result.claims:
        supporting = [
            {"url": u, "title": url_to_title.get(u, u)}
            for u in c.supporting_urls
            if u
        ]
        claim_dicts.append(
            ClaimItem(
                statement=c.statement,
                verification_status=c.verification_status,
                confidence=c.confidence,
                supporting_sources=supporting,
                conflicting_details=c.conflicting_details,
            ).model_dump()
        )

    # Trigger at most `max_verification_followups` targeted follow-up search
    if (
        result.followup_query
        and followups_done < settings.max_verification_followups
    ):
        logger.info("Verifier triggering follow-up search: %s", result.followup_query)
        return {
            "claims": claim_dicts,
            "followup_queries": [result.followup_query],
            "verification_followups_done": followups_done + 1,
            "status": "researching",
        }

    session_uuid: uuid.UUID | None = None
    if state.get("session_id"):
        try:
            session_uuid = uuid.UUID(str(state["session_id"]))
        except ValueError:
            session_uuid = None

    if db is not None and session_uuid is not None:
        await db.execute(delete(Claim).where(Claim.session_id == session_uuid))
        for item in claim_dicts:
            db.add(
                Claim(
                    session_id=session_uuid,
                    statement=item["statement"],
                    verification_status=item["verification_status"],
                    confidence=item["confidence"],
                    supporting_sources=item["supporting_sources"],
                    conflicting_details=item.get("conflicting_details"),
                )
            )
        await db.execute(
            update(ResearchSession)
            .where(ResearchSession.id == session_uuid)
            .values(status="synthesizing")
        )
        await db.commit()

    return {
        "claims": claim_dicts,
        "followup_queries": [],
        "status": "synthesizing",
    }
