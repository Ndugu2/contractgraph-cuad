from __future__ import annotations

import hashlib
import math
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from selfgraph import SelfGraph
from selfgraph.stores.hydradb import HydraDBStore
from dotenv import load_dotenv

from .chunking import Passage, split_contract
from .dataset import ClauseQuestion, Contract
from .llm import OpenAIProvider

TOP_K = 8
CONTEXT_WORD_BUDGET = 3200
GRAPH_INSTRUCTIONS = {
    "entities": (
        "Extract contract parties, organizations, people, defined terms, dates, "
        "amounts, rights, duties, clauses, and legal concepts. Prefer exact names "
        "and values appearing in the supplied contract text."
    ),
    "relations": (
        "Extract explicit contractual relationships, including who owes an "
        "obligation to whom, which party grants a right, dates that define a term, "
        "and clauses that modify or restrict other obligations. Do not infer facts "
        "that the text does not state."
    ),
}


class ClauseSpan(BaseModel):
    text: str = Field(description="Verbatim clause span from the supplied evidence; empty only for abstention.")
    confidence: float = Field(ge=0, le=1, description="Confidence that this span is a CUAD answer.")
    citations: list[int] = Field(description="Evidence numbers supporting the span.")


class ClauseAnswer(BaseModel):
    spans: list[ClauseSpan]


@dataclass(frozen=True)
class CostRates:
    input_per_million: float
    output_per_million: float
    embedding_per_million: float


@dataclass
class EngineConfig:
    uri: str
    username: str
    token: str
    api_key: str
    answer_model: str
    embedding_model: str
    rates: CostRates | None


def load_config(*, require_rates: bool = True) -> EngineConfig:
    load_dotenv()
    required = ("HYDRADB_TOKEN", "OPENAI_API_KEY")
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")
    rate_keys = (
        "OPENAI_INPUT_USD_PER_MILLION",
        "OPENAI_OUTPUT_USD_PER_MILLION",
        "OPENAI_EMBEDDING_USD_PER_MILLION",
    )
    rate_values = {key: os.environ.get(key, "").strip() for key in rate_keys}
    configured_rates = [bool(value) for value in rate_values.values()]
    if any(configured_rates) and not all(configured_rates):
        raise ValueError("Set all three provider pricing rates or leave all three blank")
    if require_rates and not all(configured_rates):
        raise ValueError(
            "All three provider pricing rates must be set using current published "
            "pricing before evaluation"
        )

    rates = None
    if all(configured_rates):
        parsed_rates: dict[str, float] = {}
        for key, value in rate_values.items():
            try:
                rate = float(value)
            except ValueError as exc:
                raise ValueError(f"{key} must be a non-negative number") from exc
            if not math.isfinite(rate) or rate < 0:
                raise ValueError(f"{key} must be a non-negative finite number")
            parsed_rates[key] = rate
        rates = CostRates(
            input_per_million=parsed_rates["OPENAI_INPUT_USD_PER_MILLION"],
            output_per_million=parsed_rates["OPENAI_OUTPUT_USD_PER_MILLION"],
            embedding_per_million=parsed_rates["OPENAI_EMBEDDING_USD_PER_MILLION"],
        )
    return EngineConfig(
        uri=os.environ.get("HYDRADB_URI", "bolt://127.0.0.1:7687"),
        username=os.environ.get("HYDRADB_USER", "neo4j"),
        token=os.environ["HYDRADB_TOKEN"],
        api_key=os.environ["OPENAI_API_KEY"],
        answer_model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        embedding_model=os.environ.get(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        ),
        rates=rates,
    )


def _namespace(title: str) -> str:
    return "cuad-" + hashlib.sha256(title.encode("utf-8")).hexdigest()[:20]


def _make_graph(store: HydraDBStore, provider: OpenAIProvider, contract: Contract) -> SelfGraph:
    return SelfGraph(
        store=store,
        llm=provider,
        namespace=_namespace(contract.title),
        instructions=GRAPH_INSTRUCTIONS,
        level="balanced",
        max_tier="max",
        extraction="llm",
        seeds="synonyms",
        rerank="lexical",
    )


async def index_graph(
    store: HydraDBStore,
    provider: OpenAIProvider,
    contracts: list[Contract],
    passages_by_contract: dict[str, list[Passage]],
) -> tuple[dict[str, SelfGraph], float]:
    graphs: dict[str, SelfGraph] = {}
    started = time.perf_counter()
    for contract in contracts:
        graph = _make_graph(store, provider, contract)
        await graph.initialize()
        graphs[contract.title] = graph
        for passage in passages_by_contract[contract.title]:
            await graph.insert.text(
                passage.text,
                source_id=passage.passage_id,
                metadata={"contract_title": contract.title},
                chunking="tokens",
            )
    return graphs, (time.perf_counter() - started) * 1000


async def embed_passages(
    provider: OpenAIProvider, passages: list[Passage], batch_size: int = 64
) -> tuple[dict[str, np.ndarray], float]:
    started = time.perf_counter()
    vectors: dict[str, list[list[float]]] = {}
    for offset in range(0, len(passages), batch_size):
        batch = passages[offset : offset + batch_size]
        batch_vectors = await provider.embed([passage.text for passage in batch])
        if len(batch_vectors) != len(batch):
            raise RuntimeError("Embedding provider returned a different number of vectors than inputs")
        for passage, vector in zip(batch, batch_vectors, strict=True):
            vectors.setdefault(passage.contract_title, []).append(vector)

    index: dict[str, np.ndarray] = {}
    for title, contract_vectors in vectors.items():
        matrix = np.asarray(contract_vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise RuntimeError("Embedding provider returned a zero-length vector")
        matrix /= norms
        index[title] = matrix
    return index, (time.perf_counter() - started) * 1000


def _graph_context(
    result: Any, contract_title: str
) -> tuple[list[dict[str, Any]], list[str]]:
    evidence = [
        {
            "index": record.n,
            "kind": record.kind,
            "source_id": contract_title,
            "record_id": record.id,
            "text": record.text,
        }
        for record in result.context_records
        if record.n is not None
    ]
    entity_names = {entity.id: entity.name for entity in result.subgraph.entities}
    path = [
        f"{entity_names.get(relation.from_entity, relation.from_entity)} "
        f"-[{relation.type}]-> "
        f"{entity_names.get(relation.to_entity, relation.to_entity)}"
        for relation in result.subgraph.relations
    ]
    return evidence, path


def _validate_citations(spans: list[ClauseSpan], evidence: list[dict[str, Any]]) -> None:
    evidence_by_index = {item["index"]: item for item in evidence}
    valid = set(evidence_by_index)
    for span in spans:
        if not span.text.strip():
            raise ValueError("Answer spans must contain a non-empty source quotation")
        unknown = set(span.citations) - valid
        if unknown:
            raise ValueError(f"Answer cited evidence numbers that were not supplied: {sorted(unknown)}")
        if not span.citations:
            raise ValueError("Every returned clause span must cite at least one evidence item")
        quote = " ".join(span.text.split()).casefold()
        cited_text = " ".join(
            " ".join(str(evidence_by_index[number]["text"]).split())
            for number in span.citations
        ).casefold()
        if quote not in cited_text:
            raise ValueError("Answer span is not present in the evidence it cites")


def limit_evidence(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    remaining = CONTEXT_WORD_BUDGET
    limited: list[dict[str, Any]] = []
    for item in evidence:
        words = item["text"].split()
        if not words or remaining == 0:
            break
        selected = words[:remaining]
        limited.append({**item, "text": " ".join(selected)})
        remaining -= len(selected)
        if len(selected) < len(words):
            break
    return limited


def _prompt_context(evidence: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{item['index']}] ({item['source_id']}) {item['text']}" for item in evidence
    )


async def answer(
    provider: OpenAIProvider,
    question: ClauseQuestion,
    evidence: list[dict[str, Any]],
) -> list[ClauseSpan]:
    if not evidence:
        return []
    result = await provider.generate(
        system=(
            "You are a contract clause extraction assistant. Return only clause text "
            "that appears verbatim in the supplied evidence. Return every distinct "
            "supporting clause needed to answer the CUAD question, or no spans when "
            "the evidence does not support an answer. Cite each span using one or "
            "more evidence numbers. Never use outside knowledge."
        ),
        user=(
            f"Contract: {question.contract_title}\n"
            f"Question: {question.question}\n\n"
            f"Evidence:\n{_prompt_context(evidence)}"
        ),
        output=ClauseAnswer,
    )
    _validate_citations(result.spans, evidence)
    return result.spans


async def graph_retrieve(
    graph: SelfGraph, question: ClauseQuestion
) -> tuple[list[dict[str, Any]], list[str]]:
    result = await graph.retrieve(
        question.question,
        k=TOP_K,
        depth=3,
        max_nodes=100,
        budget_tokens=7000,
        numbered=True,
    )
    evidence, path = _graph_context(result, question.contract_title)
    return limit_evidence(evidence), path


async def vector_retrieve(
    provider: OpenAIProvider,
    question: ClauseQuestion,
    passages: list[Passage],
    vectors: np.ndarray,
) -> list[dict[str, Any]]:
    query_vector = np.asarray((await provider.embed([question.question]))[0], dtype=np.float32)
    norm = np.linalg.norm(query_vector)
    if norm == 0:
        raise RuntimeError("Embedding provider returned a zero-length query vector")
    scores = vectors @ (query_vector / norm)
    selected = np.argsort(scores)[-min(TOP_K, len(passages)) :][::-1]
    evidence = [
        {
            "index": index + 1,
            "kind": "passage",
            "source_id": passages[int(row)].passage_id,
            "text": passages[int(row)].text,
            "score": float(scores[int(row)]),
        }
        for index, row in enumerate(selected)
    ]
    return limit_evidence(evidence)


def make_store(config: EngineConfig) -> HydraDBStore:
    return HydraDBStore(
        config.uri,
        auth=(config.username, config.token),
    )


def passages_for(
    contracts: list[Contract],
) -> tuple[dict[str, list[Passage]], list[Passage]]:
    by_contract = {contract.title: split_contract(contract) for contract in contracts}
    flattened = [passage for passages in by_contract.values() for passage in passages]
    if not flattened:
        raise ValueError("The selected CUAD split contains no contract text")
    return by_contract, flattened


def candidate_predictions(spans: list[ClauseSpan]) -> list[dict[str, Any]]:
    return [
        {
            "text": span.text,
            "probability": span.confidence,
            "citations": span.citations,
        }
        for span in spans
    ]
