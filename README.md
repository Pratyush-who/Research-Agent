# Autonomous Research Agent

An agentic AI research system built with **Python, LangGraph, FastAPI, PostgreSQL (`pgvector`), and Docker**. Given any research topic, it decomposes the task into subtasks, searches the web, extracts and indexes source content into `pgvector`, cross-checks claims for conflicts and unsupported statements, generates a cited Markdown report, and supports grounded follow-up Q&A.

## Architecture

```mermaid
flowchart LR
    U[User / FastAPI] --> P[Planner Node]
    P --> R[Researcher Node]
    R -->|Tavily + httpx/trafilatura| V[(PostgreSQL + pgvector)]
    V -->|Semantic RAG| R
    R --> F[Verifier Node]
    F -->|Critical gap? max 1| R
    F --> S[Synthesizer Node]
    S --> DB[(Reports & Chat Memory)]
    U -->|POST /research/id/ask| DB
```

## Tech Stack
- **Orchestration & Memory**: LangGraph (`StateGraph` + `AsyncPostgresSaver`)
- **Backend API**: FastAPI (async endpoints + SSE streaming)
- **Database & Vector Store**: PostgreSQL 16 + `pgvector` (HNSW cosine index)
- **LLM & Embeddings**: Google Gemini (`gemini-2.5-flash` / `models/gemini-embedding-001`) via LangChain
- **Search & Extraction**: Tavily Search API, `httpx`, `trafilatura`, `BeautifulSoup4`
- **Containers**: Docker & Docker Compose

## Quick Start (Docker)

1. Copy the environment template and add your API keys:
   ```bash
   cp .env.example .env
   ```
2. Start PostgreSQL (`pgvector`) and the FastAPI server:
   ```bash
   docker compose up --build
   ```
3. Check health:
   ```bash
   curl http://localhost:8000/health
   ```

## Example API Usage

**Start a research job:**
```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"topic": "Compare the backend job market for Go and Java in India in 2026.", "stream": false}'
```

**Poll status & retrieve report:**
```bash
curl http://localhost:8000/research/<session_id>
```

**Ask a follow-up question:**
```bash
curl -X POST http://localhost:8000/research/<session_id>/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which cities in India have the highest demand for Go?"}'
```

## Running Tests

```bash
pytest -v
```
