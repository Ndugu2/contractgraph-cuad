from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset import CUAD_ARCHIVE_SHA256, CuadTestSet, load_test_set
from .engine import (
    CostRates,
    EngineConfig,
    answer,
    candidate_predictions,
    embed_passages,
    graph_retrieve,
    index_graph,
    load_config,
    make_store,
    passages_for,
    vector_retrieve,
)
from .llm import OpenAICompatibleProvider
from .metrics import (
    category_metrics,
    latency_summary,
    official_cuad_metrics,
    top_prediction_accuracy,
)
from .usage import Usage


def _cost(usage: Usage, rates: CostRates) -> float:
    return usage.cost(
        rates.input_per_million,
        rates.output_per_million,
        rates.embedding_per_million,
    )


def _system_summary(
    predictions: dict[str, list[dict[str, Any]]],
    gold: dict[str, tuple[str, ...]],
    usage: Usage,
    index_usage: Usage,
    index_ms: float,
    latency_ms: list[float],
    rates: CostRates,
    question_count: int,
) -> dict[str, Any]:
    index_cost = _cost(index_usage, rates)
    runtime_cost = _cost(usage, rates)
    per_question_cost = (index_cost + runtime_cost) / question_count
    avg_latency = sum(latency_ms) / len(latency_ms) if latency_ms else 0.0
    metrics = official_cuad_metrics(gold, predictions)
    metrics["top_prediction_accuracy"] = top_prediction_accuracy(gold, predictions)
    metrics["by_category"] = category_metrics(gold, predictions)
    return {
        "metrics": metrics,
        "questions": question_count,
        "usage": usage.as_dict(),
        "index_usage": index_usage.as_dict(),
        "index_cost_usd": index_cost,
        "runtime_cost_usd": runtime_cost,
        "mean_cost_per_question_usd": per_question_cost,
        "index_latency_ms": index_ms,
        "latency": latency_summary(latency_ms),
        "mean_online_latency_ms": avg_latency,
        "mean_amortized_latency_ms": avg_latency + index_ms / question_count,
    }


def _comparison(
    graph: dict[str, Any],
    vector: dict[str, Any],
) -> dict[str, Any]:
    graph_accuracy = graph["metrics"]["top_prediction_accuracy"]
    vector_accuracy = vector["metrics"]["top_prediction_accuracy"]
    graph_aupr = graph["metrics"]["aupr"]
    vector_aupr = vector["metrics"]["aupr"]
    graph_cost = graph["mean_cost_per_question_usd"]
    vector_cost = vector["mean_cost_per_question_usd"]
    graph_latency = graph["mean_online_latency_ms"]
    vector_latency = vector["mean_online_latency_ms"]
    return {
        "top_prediction_accuracy_delta": graph_accuracy - vector_accuracy,
        "aupr_delta": graph_aupr - vector_aupr,
        "cost_per_question_delta_usd": graph_cost - vector_cost,
        "latency_delta_ms": graph_latency - vector_latency,
        "cost_per_question_ratio": (
            graph_cost / vector_cost if vector_cost > 0 else None
        ),
        "latency_ratio": (
            graph_latency / vector_latency if vector_latency > 0 else None
        ),
    }


def _graph_work_report(
    answers: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    path_counts = [
        len(answer["contractgraph"]["path"])
        for answer in answers.values()
    ]
    questions_with_paths = sum(count > 0 for count in path_counts)
    evidence_counts = [
        len(answer["contractgraph"]["evidence"])
        for answer in answers.values()
    ]
    return {
        "questions_with_relationship_paths": questions_with_paths,
        "questions_with_relationship_paths_fraction": (
            questions_with_paths / len(answers) if answers else 0.0
        ),
        "mean_relationships_per_answer": (
            sum(path_counts) / len(path_counts) if path_counts else 0.0
        ),
        "mean_evidence_items_per_answer": (
            sum(evidence_counts) / len(evidence_counts) if evidence_counts else 0.0
        ),
    }


async def run_evaluation(
    *,
    limit_questions: int = 0,
    output_path: Path = Path("results/cuad-evaluation.json"),
    test_set: CuadTestSet | None = None,
    config: EngineConfig | None = None,
) -> dict[str, Any]:
    config = config or load_config()
    rates = config.rates
    if rates is None:
        raise ValueError("Provider pricing rates are required to run an evaluation")
    test_set = test_set or load_test_set()
    questions = list(test_set.questions)
    if limit_questions:
        if limit_questions < 1:
            raise ValueError("limit_questions must be a positive number or 0 for the full split")
        questions = questions[:limit_questions]
    if not questions:
        raise ValueError("The selected CUAD test split contains no questions")

    selected_titles = {question.contract_title for question in questions}
    contracts = [contract for contract in test_set.contracts if contract.title in selected_titles]
    contract_map = {contract.title: contract for contract in contracts}
    if set(contract_map) != selected_titles:
        raise ValueError("CUAD questions refer to contracts missing from the test split")
    passages_by_contract, all_passages = passages_for(contracts)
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
        graph_start = usage.snapshot()
        graphs, graph_index_ms = await index_graph(
            store,
            provider,
            contracts,
            passages_by_contract,
            extraction=config.graph_extraction,
        )
        graph_index_usage = usage.since(graph_start)

        vector_start = usage.snapshot()
        vector_index, vector_index_ms = await embed_passages(provider, all_passages)
        vector_index_usage = usage.since(vector_start)

        predictions: dict[str, dict[str, list[dict[str, Any]]]] = {
            "contractgraph": {},
            "graph_without_paths": {},
            "vector_rag": {},
        }
        gold = {question.question_id: question.answers for question in questions}
        evidence_by_question: dict[str, dict[str, Any]] = {}
        latencies: dict[str, list[float]] = {
            "contractgraph": [], "graph_without_paths": [], "vector_rag": []
        }
        runtime_usage: dict[str, Usage] = {
            "contractgraph": Usage(),
            "graph_without_paths": Usage(),
            "vector_rag": Usage(),
        }

        for question in questions:
            graph_before = usage.snapshot()
            started = time.perf_counter()
            graph_evidence, graph_path = await graph_retrieve(
                graphs[question.contract_title], question
            )
            graph_spans = await answer(
                provider, question, graph_evidence, relationship_path=graph_path
            )
            graph_latency = (time.perf_counter() - started) * 1000
            latencies["contractgraph"].append(graph_latency)
            graph_usage = usage.since(graph_before)
            runtime_usage["contractgraph"] = runtime_usage["contractgraph"] + graph_usage
            predictions["contractgraph"][question.question_id] = candidate_predictions(
                graph_spans
            )

            ablation_before = usage.snapshot()
            ablation_started = time.perf_counter()
            ablation_spans = await answer(provider, question, graph_evidence)
            ablation_latency = (time.perf_counter() - ablation_started) * 1000
            latencies["graph_without_paths"].append(ablation_latency)
            ablation_usage = usage.since(ablation_before)
            runtime_usage["graph_without_paths"] = (
                runtime_usage["graph_without_paths"] + ablation_usage
            )
            predictions["graph_without_paths"][question.question_id] = (
                candidate_predictions(ablation_spans)
            )

            vector_before = usage.snapshot()
            started = time.perf_counter()
            passages = passages_by_contract[question.contract_title]
            vector_evidence = await vector_retrieve(
                provider, question, passages, vector_index[question.contract_title]
            )
            vector_spans = await answer(provider, question, vector_evidence)
            vector_latency = (time.perf_counter() - started) * 1000
            latencies["vector_rag"].append(vector_latency)
            vector_usage = usage.since(vector_before)
            runtime_usage["vector_rag"] = runtime_usage["vector_rag"] + vector_usage
            predictions["vector_rag"][question.question_id] = candidate_predictions(
                vector_spans
            )
            evidence_by_question[question.question_id] = {
                "contract": question.contract_title,
                "question": question.question,
                "contractgraph": {
                    "spans": [span.model_dump() for span in graph_spans],
                    "evidence": graph_evidence,
                    "path": graph_path,
                    "latency_ms": graph_latency,
                    "usage": graph_usage.as_dict(),
                    "runtime_cost_usd": _cost(graph_usage, rates),
                    "amortized_cost_usd": (
                        _cost(graph_usage, rates)
                        + _cost(graph_index_usage, rates) / len(questions)
                    ),
                },
                "graph_without_paths": {
                    "spans": [span.model_dump() for span in ablation_spans],
                    "evidence": graph_evidence,
                    "path": [],
                    "latency_ms": ablation_latency,
                    "usage": ablation_usage.as_dict(),
                    "runtime_cost_usd": _cost(ablation_usage, rates),
                    "amortized_cost_usd": (
                        _cost(ablation_usage, rates)
                        + _cost(graph_index_usage, rates) / len(questions)
                    ),
                },
                "vector_rag": {
                    "spans": [span.model_dump() for span in vector_spans],
                    "evidence": vector_evidence,
                    "path": [],
                    "latency_ms": vector_latency,
                    "usage": vector_usage.as_dict(),
                    "runtime_cost_usd": _cost(vector_usage, rates),
                    "amortized_cost_usd": (
                        _cost(vector_usage, rates)
                        + _cost(vector_index_usage, rates) / len(questions)
                    ),
                },
            }

        report = {
            "benchmark": {
                "name": "CUAD v1",
                "source": "https://github.com/The-Atticus-Project/cuad",
                "split": "official test.json",
                "archive_sha256": CUAD_ARCHIVE_SHA256,
                "questions_evaluated": len(questions),
                "contracts_indexed": len(contracts),
                "is_full_test_split": len(questions) == len(test_set.questions),
                "answer_model": config.answer_model,
                "embedding_model": config.embedding_model,
                "top_k": 8,
                "max_evidence_words_per_question": 3200,
                "chunk_words": 400,
                "chunk_overlap_words": 60,
                "graph_depth": 3,
                "graph_max_nodes": 100,
                "graph_extraction": config.graph_extraction,
                "same_contract_scope": True,
                "indexed_text_excludes_gold_annotations": True,
                "pricing_usd_per_million_tokens": {
                    "input": rates.input_per_million,
                    "output": rates.output_per_million,
                    "embedding": rates.embedding_per_million,
                },
                "cost_basis": (
                    "Provider-reported usage tokens; one-time graph extraction/vector "
                    "embedding cost is divided by evaluated question count. Prices are "
                    "the explicit values supplied in the environment. "
                    "If an embedding API omits usage metadata, embedding cost is "
                    "estimated from input characters (approximately 4 characters "
                    "per token) and this is marked in usage."
                ),
                "cost_rates_source": "Explicit environment configuration; verify against provider pricing on evaluation date.",
                "scoring": (
                    "Official CUAD IoU-style multi-span AUPR and precision at 80%/90% "
                    "recall, plus top-prediction accuracy at the official 0.5 Jaccard "
                    "threshold. Empty predictions are correct for unanswerable items."
                ),
            },
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "systems": {
                "contractgraph": _system_summary(
                    predictions["contractgraph"],
                    gold,
                    runtime_usage["contractgraph"],
                    graph_index_usage,
                    graph_index_ms,
                    latencies["contractgraph"],
                    rates,
                    len(questions),
                ),
                "graph_without_paths": _system_summary(
                    predictions["graph_without_paths"],
                    gold,
                    runtime_usage["graph_without_paths"],
                    graph_index_usage,
                    graph_index_ms,
                    latencies["graph_without_paths"],
                    rates,
                    len(questions),
                ),
                "vector_rag": _system_summary(
                    predictions["vector_rag"],
                    gold,
                    runtime_usage["vector_rag"],
                    vector_index_usage,
                    vector_index_ms,
                    latencies["vector_rag"],
                    rates,
                    len(questions),
                ),
            },
            "comparison": _comparison(
                {
                    "metrics": official_cuad_metrics(
                        gold, predictions["contractgraph"]
                    )
                    | {"top_prediction_accuracy": top_prediction_accuracy(
                        gold, predictions["contractgraph"]
                    )},
                    "mean_cost_per_question_usd": (
                        _cost(graph_index_usage, rates)
                        + _cost(runtime_usage["contractgraph"], rates)
                    )
                    / len(questions),
                    "mean_online_latency_ms": (
                        sum(latencies["contractgraph"])
                        / len(latencies["contractgraph"])
                        if latencies["contractgraph"]
                        else 0.0
                    ),
                },
                {
                    "metrics": official_cuad_metrics(
                        gold, predictions["vector_rag"]
                    )
                    | {"top_prediction_accuracy": top_prediction_accuracy(
                        gold, predictions["vector_rag"]
                    )},
                    "mean_cost_per_question_usd": (
                        _cost(vector_index_usage, rates)
                        + _cost(runtime_usage["vector_rag"], rates)
                    )
                    / len(questions),
                    "mean_online_latency_ms": (
                        sum(latencies["vector_rag"])
                        / len(latencies["vector_rag"])
                        if latencies["vector_rag"]
                        else 0.0
                    ),
                },
            ),
            "path_ablation": {
                "same_graph_retrieved_evidence": True,
                "same_answer_model": True,
                "paths_in_prompt": {
                    "contractgraph": True,
                    "graph_without_paths": False,
                },
                "top_prediction_accuracy_delta": (
                    top_prediction_accuracy(gold, predictions["contractgraph"])
                    - top_prediction_accuracy(gold, predictions["graph_without_paths"])
                ),
                "aupr_delta": (
                    official_cuad_metrics(gold, predictions["contractgraph"])["aupr"]
                    - official_cuad_metrics(gold, predictions["graph_without_paths"])["aupr"]
                ),
            },
            "graph_work": _graph_work_report(evidence_by_question),
            "answers": evidence_by_question,
        }
    finally:
        await store.close()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
