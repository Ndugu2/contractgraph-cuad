from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    llm_calls: int = 0
    embedding_calls: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.embedding_tokens + other.embedding_tokens,
            self.llm_calls + other.llm_calls,
            self.embedding_calls + other.embedding_calls,
        )

    def add_llm(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.input_tokens += prompt_tokens
        self.output_tokens += completion_tokens
        self.llm_calls += 1

    def add_embedding(self, prompt_tokens: int) -> None:
        self.embedding_tokens += prompt_tokens
        self.embedding_calls += 1

    def snapshot(self) -> "Usage":
        return Usage(
            self.input_tokens,
            self.output_tokens,
            self.embedding_tokens,
            self.llm_calls,
            self.embedding_calls,
        )

    def since(self, before: "Usage") -> "Usage":
        return Usage(
            self.input_tokens - before.input_tokens,
            self.output_tokens - before.output_tokens,
            self.embedding_tokens - before.embedding_tokens,
            self.llm_calls - before.llm_calls,
            self.embedding_calls - before.embedding_calls,
        )

    def cost(
        self,
        input_rate: float,
        output_rate: float,
        embedding_rate: float,
    ) -> float:
        return (
            self.input_tokens * input_rate
            + self.output_tokens * output_rate
            + self.embedding_tokens * embedding_rate
        ) / 1_000_000

    def as_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "embedding_tokens": self.embedding_tokens,
            "llm_calls": self.llm_calls,
            "embedding_calls": self.embedding_calls,
        }
