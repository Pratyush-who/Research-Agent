"""Synthesizer node: generates a structured Markdown report with numbered citations."""

import logging
from typing import Any
import uuid

from pydantic import BaseModel, Field
from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Report, ResearchSession
from app.graph.state import CitationItem, ResearchState
from app.tools.llm import LLMClient, get_llm_client

logger = logging.getLogger(__name__)

SYNTHESIZER_SYSTEM_PROMPT = """You are a senior research writer producing an executive-grade Markdown report.
Use ONLY the provided subtask findings, verified/conflicting/unsupported claims, and numbered sources.

Required report structure:
1. `# <Clear Report Title>`
2. `## Executive Summary` — concise synthesis of key takeaways with inline citations like [1].
3. Detailed thematic sections covering each subtask with specific data, comparisons, and inline citations `[n]`.
4. `## Conflicting Information` — explicitly compare conflicting claims and cite the disagreeing sources (or state if no conflicts were found).
5. `## Unsupported / Low-Confidence Claims` — list claims backed by only a single source or weak evidence (or state if none were found).
6. `## References` — numbered list matching the exact source indices `[1]`, `[2]`, etc. with title and URL.

Strict rules:
- Never fabricate statistics, URLs, or citation numbers.
- Only cite indices from the provided Source Index."""


class SynthesizedReport(BaseModel):
    """Structured output for the final research report."""

    title: str = Field(description="Concise report title")
    markdown_content: str = Field(description="Full Markdown report with inline [n] citations")


def _build_citation_index(state: ResearchState) -> list[CitationItem]:
    """Build a deterministic 1-based citation list from evidence and claims."""
    seen: dict[str, str] = {}

    for item in state.get("evidence", []):
        url = item.get("url", "").strip()
        if url and url not in seen:
            seen[url] = item.get("title") or url

    for claim in state.get("claims", []):
        for src in claim.get("supporting_sources", []):
            url = (src.get("url") or "").strip()
            if url and url not in seen:
                seen[url] = src.get("title") or url

    return [
        CitationItem(index=idx, url=url, title=title)
        for idx, (url, title) in enumerate(seen.items(), start=1)
    ]


async def synthesizer_node(
    state: ResearchState,
    llm_client: LLMClient | None = None,
    db: AsyncSession | None = None,
) -> dict[str, Any]:
    """Synthesize verified findings into a structured Markdown report with citations."""
    client = llm_client or get_llm_client()
    citations = _build_citation_index(state)
    url_to_index = {c.url: c.index for c in citations}

    source_index_text = "\n".join(
        f"[{c.index}] {c.title} — {c.url}" for c in citations
    ) or "No external sources available."

    subtask_text = "\n\n".join(
        f"### {st.get('title', 'Subtask')}\n{st.get('summary', 'No summary.')}"
        for st in state.get("subtasks", [])
    )

    claims_lines: list[str] = []
    for cl in state.get("claims", []):
        indices = [
            f"[{url_to_index[s['url']]}]"
            for s in cl.get("supporting_sources", [])
            if s.get("url") in url_to_index
        ]
        cite_str = " ".join(indices) if indices else "No source index"
        line = (
            f"- [{cl.get('verification_status', 'unsupported').upper()} | "
            f"conf={cl.get('confidence', 0.0):.2f}] {cl.get('statement', '')} ({cite_str})"
        )
        if cl.get("conflicting_details"):
            line += f"\n  Conflict details: {cl['conflicting_details']}"
        claims_lines.append(line)

    user_prompt = (
        f"Research Topic: {state['topic']}\n\n"
        f"Source Index:\n{source_index_text}\n\n"
        f"Subtask Findings:\n{subtask_text or 'None'}\n\n"
        f"Verified & Flagged Claims:\n{chr(10).join(claims_lines) or 'None'}"
    )

    report = await client.generate_structured(
        system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=SynthesizedReport,
        temperature=0.2,
    )

    citation_dicts = [c.model_dump() for c in citations]

    session_uuid: uuid.UUID | None = None
    if state.get("session_id"):
        try:
            session_uuid = uuid.UUID(str(state["session_id"]))
        except ValueError:
            session_uuid = None

    if db is not None and session_uuid is not None:
        await db.execute(delete(Report).where(Report.session_id == session_uuid))
        db.add(
            Report(
                session_id=session_uuid,
                title=report.title,
                markdown_content=report.markdown_content,
                citations=citation_dicts,
            )
        )
        await db.execute(
            update(ResearchSession)
            .where(ResearchSession.id == session_uuid)
            .values(status="completed")
        )
        await db.commit()

    return {
        "report_title": report.title,
        "report_markdown": report.markdown_content,
        "citations": citation_dicts,
        "status": "completed",
    }
