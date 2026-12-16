from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .dataset import ClauseQuestion, Contract
from .engine import (
    EngineConfig,
    answer,
    embed_passages,
    graph_retrieve,
    index_document_set,
    index_graph,
    limit_evidence,
    load_config,
    make_store,
    passages_for,
    vector_retrieve,
)
from .llm import OpenAICompatibleProvider
from .usage import Usage


class HistoryClaim(BaseModel):
    text: str
    citations: list[int] = Field(min_length=1)


class DocumentHistoryAnswer(BaseModel):
    summary: str
    changes: list[HistoryClaim]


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
    passages_by_contract, all_passages = passages_for([contract])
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
        if config.interactive_retrieval == "vector":
            vector_index, _ = await embed_passages(provider, all_passages)
            evidence = await vector_retrieve(
                provider,
                question,
                passages_by_contract[contract.title],
                vector_index[contract.title],
            )
            path = []
        else:
            evidence, path = await graph_retrieve(graphs[contract.title], question)
        spans = await answer(provider, question, evidence, path)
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


async def review_document_set(
    documents: list[dict[str, str]],
    question_text: str,
    *,
    config: EngineConfig | None = None,
) -> dict[str, Any]:
    if len(documents) < 2:
        raise ValueError("Upload at least two related contract documents")
    if not question_text.strip():
        raise ValueError("question must not be empty")
    for document in documents:
        if not document["text"].strip():
            raise ValueError(f"{document['name']} contains no readable text")
        if not document["effective_date"].strip():
            raise ValueError(f"Add an effective date for {document['name']}")
        try:
            date.fromisoformat(document["effective_date"])
        except ValueError as exc:
            raise ValueError(
                f"Use a valid YYYY-MM-DD effective date for {document['name']}"
            ) from exc

    config = config or load_config(require_rates=False)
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
    question = ClauseQuestion(
        question_id="contract-history__interactive",
        contract_title="Contract history",
        question=question_text,
        answers=(),
    )
    try:
        graph, index_ms = await index_document_set(
            store, provider, documents, extraction=config.graph_extraction
        )
        query_started = time.perf_counter()
        effective_dates = sorted({item["effective_date"] for item in documents})
        snapshots = [effective_dates[-1]]
        if len(effective_dates) > 1:
            snapshots.append(effective_dates[0])
        evidence = []
        path = []
        seen_records: set[str] = set()
        for snapshot in snapshots:
            snapshot_evidence, snapshot_path = await graph_retrieve(
                graph, question, as_of=snapshot
            )
            path.extend(item for item in snapshot_path if item not in path)
            for item in snapshot_evidence:
                record_id = str(item.get("record_id", item["text"]))
                if record_id in seen_records:
                    continue
                seen_records.add(record_id)
                evidence.append({**item, "index": len(evidence) + 1})
        evidence = limit_evidence(evidence)
        if evidence:
            history = await provider.generate(
                system=(
                    "You review dated contract documents. Compare facts across the "
                    "provided versions and identify what changed, what stayed the "
                    "same, and which version is latest by effective date. Treat each "
                    "document as a separate source. Every change must cite one or "
                    "more supplied evidence numbers. Do not infer a date or claim "
                    "that is not supported by the cited text. If the evidence does "
                    "not establish a change, say so."
                ),
                user=(
                    f"Question: {question_text}\n\n"
                    + (
                        "Graph paths for navigation; verify every statement against "
                        "the cited text:\n" + "\n".join(path) + "\n\n"
                        if path else ""
                    )
                    + "Dated source evidence:\n" + "\n\n".join(
                        f"[{item['index']}] {item['text']}" for item in evidence
                    )
                ),
                output=DocumentHistoryAnswer,
            )
            valid_citations = {item["index"] for item in evidence}
            if any(set(claim.citations) - valid_citations for claim in history.changes):
                raise ValueError("History answer cited evidence that was not supplied")
            if any(not claim.citations for claim in history.changes):
                raise ValueError("Every history finding must cite source evidence")
        else:
            history = DocumentHistoryAnswer(
                summary="No supporting evidence was found in the uploaded documents.",
                changes=[],
            )
        query_ms = (time.perf_counter() - query_started) * 1000
    finally:
        await store.close()

    rates = config.rates
    return {
        "contract": "Contract history",
        "question": question_text,
        "answer": history.summary,
        "changes": [claim.model_dump() for claim in history.changes],
        "evidence": evidence,
        "graph_path": path,
        "documents": [
            {"name": item["name"], "effective_date": item["effective_date"]}
            for item in documents
        ],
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
