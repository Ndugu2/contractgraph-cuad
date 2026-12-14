import pytest

from contractgraph.metrics import (
    category_from_question_id,
    category_metrics,
    jaccard,
    latency_summary,
    official_cuad_metrics,
    top_prediction_accuracy,
)
from contractgraph.engine import ClauseSpan, _validate_citations


def test_jaccard_matches_official_token_set_threshold():
    assert jaccard("ABC Corp., Inc.", "abc corp inc") == 1
    assert jaccard(
        "payment due in 30 days", "payment due after 30 days"
    ) == pytest.approx(2 / 3)


def test_official_metrics_require_one_prediction_entry_per_gold_question():
    gold = {"q1": ["California"], "q2": []}
    predictions = {
        "q1": [{"text": "California", "probability": 0.9}],
        "q2": [],
    }

    scores = official_cuad_metrics(gold, predictions)

    assert scores["aupr"] == 1
    assert scores["precision_at_80_recall"] == 1
    assert scores["precision_at_90_recall"] == 1
    assert top_prediction_accuracy(gold, predictions) == 1
    with pytest.raises(ValueError, match="prediction IDs differ"):
        official_cuad_metrics(gold, {"q1": []})


def test_answer_citations_must_resolve_to_verbatim_evidence():
    evidence = [{"index": 1, "text": "The term is two years."}]
    _validate_citations(
        [ClauseSpan(text="two years", confidence=0.9, citations=[1])],
        evidence,
    )
    with pytest.raises(ValueError, match="not present"):
        _validate_citations(
            [ClauseSpan(text="three years", confidence=0.9, citations=[1])],
            evidence,
        )


def test_category_and_latency_summaries_are_reportable():
    gold = {
        "contract__Governing Law": ["California"],
        "contract__Parties": ["Acme"],
    }
    predictions = {
        "contract__Governing Law": [{"text": "California", "probability": 0.9}],
        "contract__Parties": [{"text": "Acme", "probability": 0.8}],
    }
    categories = category_metrics(gold, predictions)

    assert category_from_question_id("contract__Governing Law") == "Governing Law"
    assert set(categories) == {"Governing Law", "Parties"}
    assert categories["Governing Law"]["top_prediction_accuracy"] == 1
    latency = latency_summary([100, 200, 300])
    assert latency["mean_ms"] == 200
    assert latency["median_ms"] == 200
