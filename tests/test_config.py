import asyncio
from contextlib import nullcontext

import pytest

from contractgraph.cli import _preflight
from contractgraph.engine import EngineConfig, load_config
from contractgraph.evaluate import run_evaluation


def test_interactive_config_does_not_require_benchmark_pricing(monkeypatch):
    monkeypatch.setattr("contractgraph.engine.load_dotenv", lambda: None)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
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
    assert config.graph_extraction == "llm"
    assert config.interactive_retrieval == "graph"
    with pytest.raises(ValueError, match="pricing rates"):
        load_config()


def test_dataset_analysis_config_does_not_require_hydradb(monkeypatch):
    monkeypatch.setattr("contractgraph.engine.load_dotenv", lambda: None)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("HYDRADB_TOKEN", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = load_config(require_rates=False, require_hydradb=False)

    assert config.api_key == "test-key"
    assert config.token == ""


def test_gemini_config_uses_compatible_endpoint_and_default_models(monkeypatch):
    monkeypatch.setattr("contractgraph.engine.load_dotenv", lambda: None)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("HYDRADB_TOKEN", "local-token")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_EMBEDDING_MODEL", raising=False)
    for key in (
        "GEMINI_INPUT_USD_PER_MILLION",
        "GEMINI_OUTPUT_USD_PER_MILLION",
        "GEMINI_EMBEDDING_USD_PER_MILLION",
    ):
        monkeypatch.delenv(key, raising=False)

    config = load_config(require_rates=False)

    assert config.api_key == "gemini-test-key"
    assert config.answer_model == "gemini-3.5-flash-lite"
    assert config.embedding_model == "gemini-embedding-2"
    assert config.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert config.concurrency == 1
    assert config.graph_extraction == "llm"
    assert config.interactive_retrieval == "vector"
    assert config.rates is None


def test_gemini_config_accepts_legacy_api_key_environment_name(monkeypatch):
    monkeypatch.setattr("contractgraph.engine.load_dotenv", lambda: None)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("HYDRADB_TOKEN", "local-token")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "gemini-test-key")

    config = load_config(require_rates=False)

    assert config.api_key == "gemini-test-key"
    assert config.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"


def test_preflight_uses_gemini_key_and_pricing(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("HYDRADB_TOKEN", "local-token")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    for key in (
        "GEMINI_INPUT_USD_PER_MILLION",
        "GEMINI_OUTPUT_USD_PER_MILLION",
        "GEMINI_EMBEDDING_USD_PER_MILLION",
    ):
        monkeypatch.setenv(key, "0")
    monkeypatch.setattr(
        "contractgraph.cli.socket.create_connection",
        lambda *_args, **_kwargs: nullcontext(),
    )

    result = _preflight()

    assert result["ready"] is True
    assert result["missing_environment"] == []


def test_load_config_rejects_partial_benchmark_pricing(monkeypatch):
    monkeypatch.setattr("contractgraph.engine.load_dotenv", lambda: None)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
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
