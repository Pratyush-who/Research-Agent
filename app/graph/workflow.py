"""Compiled LangGraph research workflow with PostgreSQL checkpointing."""

from collections.abc import AsyncIterator
import logging
from typing import Any
import uuid

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import ResearchSession
from app.db.session import AsyncSessionLocal
from app.graph.planner import planner_node
from app.graph.researcher import researcher_node
from app.graph.state import ResearchState
from app.graph.synthesizer import synthesizer_node
from app.graph.verifier import should_continue_after_verification, verifier_node
from app.tools.llm import LLMClient, get_llm_client
from app.tools.search import WebSearchTool

logger = logging.getLogger(__name__)


def build_research_graph(
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    llm_client: LLMClient | None = None,
    search_tool: WebSearchTool | None = None,
    db: AsyncSession | None = None,
):
    """Build and compile the Planner -> Researcher -> Verifier -> Synthesizer StateGraph."""
    client = llm_client or get_llm_client()
    search = search_tool or WebSearchTool()

    async def _planner(state: ResearchState) -> dict[str, Any]:
        return await planner_node(state, llm_client=client, db=db)

    async def _researcher(state: ResearchState) -> dict[str, Any]:
        return await researcher_node(
            state, llm_client=client, search_tool=search, db=db
        )

    async def _verifier(state: ResearchState) -> dict[str, Any]:
        return await verifier_node(state, llm_client=client, db=db)

    async def _synthesizer(state: ResearchState) -> dict[str, Any]:
        return await synthesizer_node(state, llm_client=client, db=db)

    graph = StateGraph(ResearchState)
    graph.add_node("planner", _planner)
    graph.add_node("researcher", _researcher)
    graph.add_node("verifier", _verifier)
    graph.add_node("synthesizer", _synthesizer)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "verifier")
    graph.add_conditional_edges(
        "verifier",
        should_continue_after_verification,
        {
            "researcher": "researcher",
            "synthesizer": "synthesizer",
        },
    )
    graph.add_edge("synthesizer", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver())


def _initial_state(session_id: uuid.UUID, topic: str) -> ResearchState:
    return {
        "session_id": str(session_id),
        "topic": topic,
        "status": "planning",
        "subtasks": [],
        "evidence": [],
        "claims": [],
        "verification_followups_done": 0,
        "followup_queries": [],
        "report_title": "",
        "report_markdown": "",
        "citations": [],
        "error": None,
    }


async def execute_research_session(
    session_id: uuid.UUID,
    topic: str,
    use_postgres_checkpointer: bool = True,
) -> ResearchState:
    """Run the full research workflow for a session and persist state in PostgreSQL."""
    settings = get_settings()
    config = {"configurable": {"thread_id": str(session_id)}}
    initial = _initial_state(session_id, topic)

    async with AsyncSessionLocal() as db:
        try:
            if use_postgres_checkpointer:
                async with AsyncPostgresSaver.from_conn_string(
                    settings.sync_database_url
                ) as checkpointer:
                    await checkpointer.setup()
                    app_graph = build_research_graph(checkpointer=checkpointer, db=db)
                    return await app_graph.ainvoke(initial, config=config)
            else:
                app_graph = build_research_graph(checkpointer=MemorySaver(), db=db)
                return await app_graph.ainvoke(initial, config=config)
        except Exception as exc:
            logger.exception("Workflow failed for session %s: %s", session_id, exc)
            await db.execute(
                update(ResearchSession)
                .where(ResearchSession.id == session_id)
                .values(status="failed", error_message=str(exc))
            )
            await db.commit()
            raise


async def stream_research_session(
    session_id: uuid.UUID,
    topic: str,
    use_postgres_checkpointer: bool = True,
) -> AsyncIterator[dict[str, Any]]:
    """Stream node-by-node updates from the research workflow."""
    settings = get_settings()
    config = {"configurable": {"thread_id": str(session_id)}}
    initial = _initial_state(session_id, topic)

    async with AsyncSessionLocal() as db:
        try:
            if use_postgres_checkpointer:
                async with AsyncPostgresSaver.from_conn_string(
                    settings.sync_database_url
                ) as checkpointer:
                    await checkpointer.setup()
                    app_graph = build_research_graph(checkpointer=checkpointer, db=db)
                    async for event in app_graph.astream(
                        initial, config=config, stream_mode="updates"
                    ):
                        yield event
            else:
                app_graph = build_research_graph(checkpointer=MemorySaver(), db=db)
                async for event in app_graph.astream(
                    initial, config=config, stream_mode="updates"
                ):
                    yield event
        except Exception as exc:
            logger.exception("Streaming workflow failed for session %s: %s", session_id, exc)
            await db.execute(
                update(ResearchSession)
                .where(ResearchSession.id == session_id)
                .values(status="failed", error_message=str(exc))
            )
            await db.commit()
            raise
