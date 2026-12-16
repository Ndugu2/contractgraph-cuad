from __future__ import annotations

import hashlib
import math
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
from selfgraph import SelfGraph
from selfgraph.stores.hydradb import HydraDBStore
from dotenv import load_dotenv

from .chunking import Passage, split_contract
from .dataset import ClauseQuestion, Contract
from .llm import OpenAICompatibleProvider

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
    base_url: str | None = None
    concurrency: int | None = None
    graph_extraction: Literal["llm", "spacy"] = "llm"
    interactive_retrieval: Literal["graph", "vector"] = "graph"


def llm_provider_from_environment() -> str:
    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if not provider:
        provider = "gemini" if os.environ.get("GEMINI_API_KEY") else "openai"
    if provider not in {"openai", "gemini"}:
        raise ValueError("LLM_PROVIDER must be either 'openai' or 'gemini'")
    return provider


def load_config(
    *, require_rates: bool = True, require_hydradb: bool = True
) -> EngineConfig:
    load_dotenv()
    provider = llm_provider_from_environment()
    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        answer_model = (
            os.environ.get("GEMINI_MODEL", "").strip() or "gemini-3.5-flash-lite"
        )
        embedding_model = (
            os.environ.get("GEMINI_EMBEDDING_MODEL", "").strip()
            or "gemini-embedding-2"
        )
        base_url = (
            os.environ.get("LLM_BASE_URL", "").strip()
            or "https://generativelanguage.googleapis.com/v1beta/openai/"
        )
        rate_prefix = "GEMINI"
        api_key_name = "GEMINI_API_KEY"
        concurrency = 1
        graph_extraction: Literal["llm", "spacy"] = "llm"
        interactive_retrieval: Literal["graph", "vector"] = "vector"
    else:
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        answer_model = os.environ.get("OPENAI_MODEL", "").strip() or "gpt-4o-mini"
        embedding_model = (
            os.environ.get("OPENAI_EMBEDDING_MODEL", "").strip()
            or "text-embedding-3-small"
        )
        base_url = os.environ.get("LLM_BASE_URL", "").strip() or None
        rate_prefix = "OPENAI"
        api_key_name = "OPENAI_API_KEY"
        concurrency = None
        graph_extraction = "llm"
        interactive_retrieval = "graph"

    required_environment = [(api_key_name, api_key)]
    if require_hydradb:
        required_environment.insert(0, ("HYDRADB_TOKEN", os.environ.get("HYDRADB_TOKEN")))
    missing = [key for key, value in required_environment if not value]
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")
    rate_keys = (
        f"{rate_prefix}_INPUT_USD_PER_MILLION",
        f"{rate_prefix}_OUTPUT_USD_PER_MILLION",
        f"{rate_prefix}_EMBEDDING_USD_PER_MILLION",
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
            input_per_million=parsed_rates[rate_keys[0]],
            output_per_million=parsed_rates[rate_keys[1]],
            embedding_per_million=parsed_rates[rate_keys[2]],
        )
    return EngineConfig(
        uri=os.environ.get("HYDRADB_URI", "bolt://127.0.0.1:7687"),
        username=os.environ.get("HYDRADB_USER", "neo4j"),
        token=os.environ.get("HYDRADB_TOKEN", ""),
        api_key=api_key,
        answer_model=answer_model,
        embedding_model=embedding_model,
        rates=rates,
        base_url=base_url,
        concurrency=concurrency,
        graph_extraction=graph_extraction,
        interactive_retrieval=interactive_retrieval,
    )


def _namespace(title: str, run_id: str) -> str:
    """Isolate each evaluation run so old graph chunks cannot affect retrieval."""
    digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:20]
    return f"cuad-{run_id}-{digest}"


def _make_graph(
    store: HydraDBStore,
    provider: OpenAICompatibleProvider,
    contract: Contract,
    *,
    extraction: Literal["llm", "spacy"] = "llm",
    run_id: str,
    contradiction: Literal["llm", "supersede"] | None = None,
) -> SelfGraph:
    options: dict[str, Any] = {}
    if contradiction is not None:
        options["contradiction"] = contradiction
    return SelfGraph(
        store=store,
        llm=provider,
        namespace=_namespace(contract.title, run_id),
        instructions=GRAPH_INSTRUCTIONS,
        level="balanced",
        max_tier="max",
        extraction=extraction,
        seeds="synonyms",
        rerank="lexical",
        **options,
    )


async def index_graph(
    store: HydraDBStore,
    provider: OpenAICompatibleProvider,
    contracts: list[Contract],
    passages_by_contract: dict[str, list[Passage]],
    *,
    extraction: Literal["llm", "spacy"] = "llm",
) -> tuple[dict[str, SelfGraph], float]:
    graphs: dict[str, SelfGraph] = {}
    # Reusing a deterministic namespace appended duplicate records on every eval,
    # making results depend on run history. A fresh run namespace keeps each
    # benchmark isolated while retaining contract-level graph scope.
    run_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    for contract in contracts:
        graph = _make_graph(
            store, provider, contract, extraction=extraction, run_id=run_id
        )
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


async def index_document_set(
    store: HydraDBStore,
    provider: OpenAICompatibleProvider,
    documents: list[dict[str, str]],
    *,
    extraction: Literal["llm", "spacy"] = "llm",
) -> tuple[SelfGraph, float]:
    """Index related dated documents together so retrieval can follow cross-document links."""
    collection = Contract("contract-history", ())
    run_id = uuid.uuid4().hex[:12]
    graph = _make_graph(
        store,
        provider,
        collection,
        extraction=extraction,
        run_id=run_id,
        contradiction="llm",
    )
    started = time.perf_counter()
    await graph.initialize()
    for document in documents:
        title = document["name"]
        effective_date = document["effective_date"]
        contract = Contract(title, (document["text"],))
        for passage in split_contract(contract):
            attributed_text = (
                f"[Source document: {title}; effective date: {effective_date}]\n"
                f"{passage.text}"
            )
            await graph.insert.text(
                attributed_text,
                source_id=f"{run_id}:{passage.passage_id}",
                metadata={"document_name": title, "effective_date": effective_date},
                event_time=effective_date,
                chunking="tokens",
            )
    return graph, (time.perf_counter() - started) * 1000


async def embed_passages(
    provider: OpenAICompatibleProvider, passages: list[Passage], batch_size: int = 64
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
    provider: OpenAICompatibleProvider,
    question: ClauseQuestion,
    evidence: list[dict[str, Any]],
    relationship_path: list[str] | None = None,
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
            + (
                "Extracted relationship paths (navigation hints; verify every claim "
                "against cited source text):\n"
                + "\n".join(f"- {path}" for path in relationship_path)
                + "\n\n"
                if relationship_path
                else ""
            )
            + f"Evidence:\n{_prompt_context(evidence)}"
        ),
        output=ClauseAnswer,
    )
    _validate_citations(result.spans, evidence)
    return result.spans


async def graph_retrieve(
    graph: SelfGraph, question: ClauseQuestion, *, as_of: str | None = None
) -> tuple[list[dict[str, Any]], list[str]]:
    options: dict[str, Any] = {}
    if as_of is not None:
        options["as_of"] = as_of
    result = await graph.retrieve(
        question.question,
        k=TOP_K,
        depth=3,
        max_nodes=100,
        budget_tokens=7000,
        numbered=True,
        **options,
    )
    evidence, path = _graph_context(result, question.contract_title)
    return limit_evidence(evidence), path


async def vector_retrieve(
    provider: OpenAICompatibleProvider,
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
