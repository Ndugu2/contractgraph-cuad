from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .dataset import ClauseQuestion, Contract
from .engine import (
    EngineConfig,
    answer,
    graph_retrieve,
    index_graph,
    load_config,
    make_store,
    passages_for,
)
from .llm import OpenAICompatibleProvider
from .usage import Usage


async def review_contract(
    contract_path: Path,
    question_text: str,
    *,
    config: EngineConfig | None = None,
) -> dict[str, Any]:
    if not question_text.strip():
        raise ValueError("question must not be empty")
    config = config or load_config(require_rates=False)
    text = contract_path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("contract file is empty")
    return await review_contract_text(text, contract_path.name, question_text, config=config)


async def review_contract_text(
    text: str,
    contract_name: str,
    question_text: str,
    *,
    config: EngineConfig | None = None,
) -> dict[str, Any]:
    if not question_text.strip():
        raise ValueError("question must not be empty")
    if not text.strip():
        raise ValueError("contract text is empty")
    config = config or load_config(require_rates=False)
    contract = Contract(contract_name, (text,))
    passages_by_contract, _ = passages_for([contract])
    question = ClauseQuestion(
        question_id=f"{contract.title}__interactive",
        contract_title=contract.title,
        question=question_text,
        answers=(),
    )
    usage = Usage()
    provider = OpenAICompatibleProvider(
        api_key=config.api_key,
        answer_model=config.answer_model,
        embedding_model=config.embedding_model,
        usage=usage,
        base_url=config.base_url,
        concurrency=config.concurrency,
    )
    store = make_store(config)
    try:
        index_started = time.perf_counter()
        graphs, _ = await index_graph(
            store,
            provider,
            [contract],
            passages_by_contract,
            extraction=config.graph_extraction,
        )
        index_ms = (time.perf_counter() - index_started) * 1000
        query_started = time.perf_counter()
        evidence, path = await graph_retrieve(graphs[contract.title], question)
        spans = await answer(provider, question, evidence)
        query_ms = (time.perf_counter() - query_started) * 1000
    finally:
        await store.close()
    rates = config.rates
    return {
        "contract": contract.title,
        "question": question_text,
        "answers": [span.model_dump() for span in spans],
        "evidence": evidence,
        "graph_path": path,
        "index_latency_ms": index_ms,
        "query_latency_ms": query_ms,
        "usage": usage.as_dict(),
        "estimated_cost_usd": (
            usage.cost(
                rates.input_per_million,
                rates.output_per_million,
                rates.embedding_per_million,
            )
            if rates
            else None
        ),
    }
