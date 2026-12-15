from __future__ import annotations

import asyncio
from typing import Any

from openai import APIError, AsyncOpenAI

from .usage import Usage


def provider_error_detail(body: object, fallback: str) -> str:
    if isinstance(body, list) and body:
        body = body[0]
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str) and message:
                return message
    return fallback


class ProviderRequestError(RuntimeError):
    pass


class OpenAICompatibleProvider:
    def __init__(
        self,
        *,
        api_key: str,
        answer_model: str,
        embedding_model: str,
        usage: Usage,
        base_url: str | None = None,
        concurrency: int | None = None,
    ) -> None:
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.answer_model = answer_model
        self.embedding_model = embedding_model
        self.usage = usage
        self.concurrency = concurrency
        self._request_gate = asyncio.Semaphore(concurrency or 8)

    async def generate(
        self, *, system: str, user: str, output: type[Any]
    ) -> Any:
        try:
            async with self._request_gate:
                response = await self.client.beta.chat.completions.parse(
                    model=self.answer_model,
                    temperature=0,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    response_format=output,
                )
        except APIError as exc:
            raise ProviderRequestError(
                provider_error_detail(exc.body, str(exc))
            ) from exc
        if response.usage is None:
            raise RuntimeError("LLM chat response omitted token usage; cost cannot be measured")
        self.usage.add_llm(response.usage.prompt_tokens, response.usage.completion_tokens)
        if not response.choices:
            raise RuntimeError("LLM chat response contained no choices")
        message = response.choices[0].message
        if message.refusal:
            raise RuntimeError(f"LLM provider refused the request: {message.refusal}")
        if message.parsed is None:
            raise RuntimeError("LLM provider returned no structured response")
        return message.parsed

    async def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            async with self._request_gate:
                response = await self.client.embeddings.create(
                    model=self.embedding_model,
                    input=texts,
                )
        except APIError as exc:
            raise ProviderRequestError(
                provider_error_detail(exc.body, str(exc))
            ) from exc
        if response.usage is None:
            raise RuntimeError("Embedding response omitted token usage; cost cannot be measured")
        self.usage.add_embedding(response.usage.prompt_tokens)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
