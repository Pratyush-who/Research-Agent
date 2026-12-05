"""Web search tool wrapping Tavily with retries and error handling."""

import asyncio
import logging

from pydantic import BaseModel, Field
from tavily import TavilyClient

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


class SearchResult(BaseModel):
    """Normalized web search result."""

    url: str
    title: str = ""
    snippet: str = ""
    score: float = Field(default=0.0)
    raw_content: str | None = None


class WebSearchTool:
    """Async wrapper around Tavily search with exponential backoff retries."""

    def __init__(
        self,
        settings: Settings | None = None,
        max_retries: int = 3,
        base_delay: float = 1.0,
    ) -> None:
        self.settings = settings or get_settings()
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._client: TavilyClient | None = None
        if self.settings.tavily_api_key:
            self._client = TavilyClient(api_key=self.settings.tavily_api_key)

    async def search(
        self,
        query: str,
        max_results: int | None = None,
        search_depth: str = "advanced",
        include_raw_content: bool = False,
    ) -> list[SearchResult]:
        """Execute a web search query and return normalized SearchResult objects."""
        if not self._client:
            raise ValueError("TAVILY_API_KEY is not configured.")

        limit = max_results or self.settings.max_search_results_per_subtask
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = await asyncio.to_thread(
                    self._client.search,
                    query=query,
                    max_results=limit,
                    search_depth=search_depth,
                    include_raw_content=include_raw_content,
                )
                raw_results = response.get("results", [])
                return [
                    SearchResult(
                        url=item.get("url", ""),
                        title=item.get("title", "") or "",
                        snippet=item.get("content", "") or "",
                        score=float(item.get("score", 0.0) or 0.0),
                        raw_content=item.get("raw_content"),
                    )
                    for item in raw_results
                    if item.get("url")
                ]
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Tavily search attempt %d/%d failed for query %r: %s",
                    attempt,
                    self.max_retries,
                    query,
                    exc,
                )
                if attempt < self.max_retries:
                    await asyncio.sleep(self.base_delay * (2 ** (attempt - 1)))

        raise RuntimeError(f"Web search failed after {self.max_retries} attempts") from last_exc
