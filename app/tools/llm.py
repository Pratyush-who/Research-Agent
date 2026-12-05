"""LLM and embedding client wrapper built on LangChain OpenAI."""

from functools import lru_cache
from typing import TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel

from app.core.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    """Unified async interface for text generation, structured output, and embeddings."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._chat_model = ChatOpenAI(
            model=self.settings.llm_model,
            api_key=self.settings.openai_api_key or None,
            temperature=0.2,
        )
        self._embeddings = OpenAIEmbeddings(
            model=self.settings.embedding_model,
            api_key=self.settings.openai_api_key or None,
        )

    async def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        """Generate an unstructured text response."""
        model = self._chat_model.bind(temperature=temperature)
        response = await model.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        return str(response.content)

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        temperature: float = 0.0,
    ) -> T:
        """Generate a validated Pydantic object using structured output."""
        structured_model = self._chat_model.bind(temperature=temperature).with_structured_output(
            schema
        )
        result = await structured_model.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        return result  # type: ignore[return-value]

    async def embed_text(self, text: str) -> list[float]:
        """Generate an embedding vector for a single string."""
        return await self._embeddings.aembed_query(text)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for a batch of strings."""
        if not texts:
            return []
        return await self._embeddings.aembed_documents(texts)


@lru_cache
def get_llm_client() -> LLMClient:
    """Return a cached LLMClient instance."""
    return LLMClient()
