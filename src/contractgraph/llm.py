from __future__ import annotations

from typing import Any

from openai import AsyncOpenAI

from .usage import Usage


class OpenAIProvider:
    def __init__(
        self,
        *,
        api_key: str,
        answer_model: str,
        embedding_model: str,
        usage: Usage,
    ) -> None:
        self.client = AsyncOpenAI(api_key=api_key)
        self.answer_model = answer_model
        self.embedding_model = embedding_model
        self.usage = usage

    async def generate(
        self, *, system: str, user: str, output: type[Any]
    ) -> Any:
        response = await self.client.beta.chat.completions.parse(
            model=self.answer_model,
            temperature=0,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format=output,
        )
        if response.usage is None:
            raise RuntimeError("OpenAI chat response omitted token usage; cost cannot be measured")
        self.usage.add_llm(response.usage.prompt_tokens, response.usage.completion_tokens)
        if not response.choices:
            raise RuntimeError("OpenAI chat response contained no choices")
        message = response.choices[0].message
        if message.refusal:
            raise RuntimeError(f"OpenAI refused the request: {message.refusal}")
        if message.parsed is None:
            raise RuntimeError("OpenAI returned no structured response")
        return message.parsed

    async def embed(self, texts: list[str]) -> list[list[float]]:
        response = await self.client.embeddings.create(
            model=self.embedding_model,
            input=texts,
        )
        if response.usage is None:
            raise RuntimeError("OpenAI embeddings response omitted token usage; cost cannot be measured")
        self.usage.add_embedding(response.usage.prompt_tokens)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
