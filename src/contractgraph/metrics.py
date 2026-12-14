from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence


def _tokens(text: str) -> set[str]:
    normalized = text.lower()
    for punctuation in (".", ",", ";", ":"):
        normalized = normalized.replace(punctuation, "")
    return set(normalized.replace("/", " ").split())


def jaccard(gold: str, predicted: str) -> float:
    gold_tokens = _tokens(gold)
    predicted_tokens = _tokens(predicted)
    union = gold_tokens | predicted_tokens
    return len(gold_tokens & predicted_tokens) / len(union) if union else 1.0


def _matches(gold: str, predicted: str, question_id: str) -> bool:
    if "Parties" in question_id:
        return jaccard(gold, predicted) >= 0.5 or gold in predicted
    return jaccard(gold, predicted) >= 0.5


def _prediction_fields(candidate: Mapping[str, object]) -> tuple[str, float]:
    text = candidate.get("text")
    probability = candidate.get("probability")
    if not isinstance(text, str):
        raise ValueError("each prediction must have a string 'text'")
    if isinstance(probability, bool) or not isinstance(probability, int | float):
        raise ValueError("each prediction must have a numeric 'probability'")
    return text, float(probability)


def _at_threshold(
    gold_by_id: Mapping[str, Sequence[str]],
    predictions: Mapping[str, Sequence[Mapping[str, object]]],
    threshold: float,
) -> tuple[float, float]:
    true_positives = false_positives = false_negatives = 0
    for question_id, gold_answers in gold_by_id.items():
        unique_predictions: dict[str, float] = {}
        for candidate in predictions[question_id]:
            text, confidence = _prediction_fields(candidate)
            if text:
                unique_predictions[text] = confidence
        selected = [
            text for text, confidence in unique_predictions.items() if confidence > threshold
        ]
        if not gold_answers:
            false_positives += len(selected)
            continue
        for gold in gold_answers:
            if any(_matches(gold, predicted, question_id) for predicted in selected):
                true_positives += 1
            else:
                false_negatives += 1
        false_positives += sum(
            not any(_matches(gold, predicted, question_id) for gold in gold_answers)
            for predicted in selected
        )
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else math.nan
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else math.nan
    )
    return precision, recall


def official_cuad_metrics(
    gold_by_id: Mapping[str, Sequence[str]],
    predictions: Mapping[str, Sequence[Mapping[str, object]]],
) -> dict[str, float]:
    """CUAD's official IoU-style multi-span precision/recall and PR-area metrics."""
    if set(gold_by_id) != set(predictions):
        missing = sorted(set(gold_by_id) - set(predictions))
        extra = sorted(set(predictions) - set(gold_by_id))
        raise ValueError(f"prediction IDs differ from gold (missing={len(missing)}, extra={len(extra)})")
    thresholds = [0.99 - step * 0.01 for step in range(99)] + [0.001, 0.0]
    points = [_at_threshold(gold_by_id, predictions, threshold) for threshold in thresholds]
    valid = [(precision, recall) for precision, recall in points if not math.isnan(precision) and not math.isnan(recall)]
    if not valid:
        return {"aupr": 0.0, "precision_at_80_recall": 0.0, "precision_at_90_recall": 0.0}

    recalls = [0.0]
    precisions = [1.0]
    for precision, recall in valid:
        recalls.append(recall)
        precisions.append(precision)
    for index in range(len(precisions) - 2, -1, -1):
        precisions[index] = max(precisions[index], precisions[index + 1])
    aupr = sum(
        (recalls[index + 1] - recalls[index])
        * (precisions[index + 1] + precisions[index])
        / 2
        for index in range(len(recalls) - 1)
    )

    def precision_at_recall(target: float) -> float:
        return next(
            (precision for precision, recall in zip(precisions[1:], recalls[1:]) if recall >= target),
            0.0,
        )

    return {
        "aupr": aupr,
        "precision_at_80_recall": precision_at_recall(0.8),
        "precision_at_90_recall": precision_at_recall(0.9),
    }


def top_prediction_accuracy(
    gold_by_id: Mapping[str, Sequence[str]],
    predictions: Mapping[str, Sequence[Mapping[str, object]]],
) -> float:
    """Fraction whose highest-confidence span overlaps a gold span at CUAD's 0.5 threshold."""
    if not gold_by_id:
        return 0.0
    correct = 0
    for question_id, gold_answers in gold_by_id.items():
        candidates = predictions[question_id]
        top = max(
            candidates,
            key=lambda item: _prediction_fields(item)[1],
            default=None,
        )
        if top is None:
            correct += not gold_answers
        else:
            predicted, _ = _prediction_fields(top)
            correct += (not gold_answers and not predicted) or any(
                _matches(gold, predicted, question_id) for gold in gold_answers
            )
    return correct / len(gold_by_id)


def percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    if percentile <= 0:
        return min(values)
    if percentile >= 100:
        return max(values)
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def latency_summary(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.fmean(values) if values else 0.0,
        "median_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "max_ms": max(values, default=0.0),
    }


def category_from_question_id(question_id: str) -> str:
    return question_id.rpartition("__")[2] or "unknown"


def category_metrics(
    gold_by_id: Mapping[str, Sequence[str]],
    predictions: Mapping[str, Sequence[Mapping[str, object]]],
) -> dict[str, dict[str, float]]:
    grouped_gold: dict[str, dict[str, Sequence[str]]] = {}
    grouped_predictions: dict[str, dict[str, Sequence[Mapping[str, object]]]] = {}
    for question_id, gold_answers in gold_by_id.items():
        category = category_from_question_id(question_id)
        grouped_gold.setdefault(category, {})[question_id] = gold_answers
        grouped_predictions.setdefault(category, {})[question_id] = predictions[question_id]
    return {
        category: {
            **official_cuad_metrics(gold, grouped_predictions[category]),
            "top_prediction_accuracy": top_prediction_accuracy(
                gold, grouped_predictions[category]
            ),
        }
        for category, gold in grouped_gold.items()
    }
