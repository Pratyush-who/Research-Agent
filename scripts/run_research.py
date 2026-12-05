"""CLI script to run a full end-to-end research session."""

import argparse
import asyncio

from app.db.models import ResearchSession
from app.db.session import AsyncSessionLocal, init_db
from app.graph.workflow import execute_research_session

DEFAULT_TOPIC = "Compare the backend job market for Go and Java in India in 2026."


async def main(topic: str, use_postgres_checkpointer: bool) -> None:
    await init_db()

    async with AsyncSessionLocal() as db:
        session = ResearchSession(topic=topic, status="planning")
        db.add(session)
        await db.commit()
        await db.refresh(session)
        session_id = session.id

    print(f"Started research session: {session_id}")
    print(f"Topic: {topic}\n")

    final_state = await execute_research_session(
        session_id=session_id,
        topic=topic,
        use_postgres_checkpointer=use_postgres_checkpointer,
    )

    print("=" * 80)
    print(final_state.get("report_markdown", "No report generated."))
    print("=" * 80)
    print(f"Total citations: {len(final_state.get('citations', []))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Autonomous Research Agent CLI")
    parser.add_argument("--topic", default=DEFAULT_TOPIC, help="Research topic")
    parser.add_argument(
        "--no-pg-checkpoint",
        action="store_true",
        help="Use in-memory checkpointer instead of AsyncPostgresSaver",
    )
    args = parser.parse_args()
    asyncio.run(main(args.topic, not args.no_pg_checkpoint))
