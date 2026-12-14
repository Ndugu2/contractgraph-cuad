import asyncio

import pytest

from contractgraph.engine import EngineConfig, load_config
from contractgraph.evaluate import run_evaluation


def test_interactive_config_does_not_require_benchmark_pricing(monkeypatch):
    monkeypatch.setenv("HYDRADB_TOKEN", "local-token")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    for key in (
        "OPENAI_INPUT_USD_PER_MILLION",
        "OPENAI_OUTPUT_USD_PER_MILLION",
        "OPENAI_EMBEDDING_USD_PER_MILLION",
    ):
        monkeypatch.delenv(key, raising=False)

    config = load_config(require_rates=False)

    assert config.rates is None
    with pytest.raises(ValueError, match="pricing rates"):
        load_config()


def test_load_config_rejects_partial_benchmark_pricing(monkeypatch):
    monkeypatch.setenv("HYDRADB_TOKEN", "local-token")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_INPUT_USD_PER_MILLION", "1")
    monkeypatch.delenv("OPENAI_OUTPUT_USD_PER_MILLION", raising=False)
    monkeypatch.delenv("OPENAI_EMBEDDING_USD_PER_MILLION", raising=False)

    with pytest.raises(ValueError, match="Set all three"):
        load_config(require_rates=False)


def test_evaluation_requires_pricing_rates():
    config = EngineConfig(
        uri="bolt://localhost:7687",
        username="neo4j",
        token="local-token",
        api_key="test-key",
        answer_model="answer-model",
        embedding_model="embedding-model",
        rates=None,
    )

    with pytest.raises(ValueError, match="pricing rates are required"):
        asyncio.run(run_evaluation(config=config))
