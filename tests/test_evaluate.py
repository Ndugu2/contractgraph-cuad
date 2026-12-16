import asyncio
from io import BytesIO

import fitz
import numpy as np
from docx import Document
from PIL import Image, ImageDraw, ImageFont
import pytest

from contractgraph.app import review_contract_text
from contractgraph.dataset import ClauseQuestion, Contract, CuadTestSet
from contractgraph.engine import ClauseSpan, CostRates, EngineConfig
from contractgraph.evaluate import _graph_work_report, run_evaluation
from contractgraph.extraction import extract_text


def test_review_contract_text_rejects_empty_input():
    with pytest.raises(ValueError, match="contract text is empty"):
        asyncio.run(review_contract_text("   ", "agreement.txt", "What is the term?"))


def test_gemini_review_uses_vector_evidence_without_graph_path(monkeypatch):
    class FakeStore:
        async def close(self):
            pass

    class FakeProvider:
        def __init__(self, *, usage, **_kwargs):
            self.usage = usage

    config = EngineConfig(
        uri="bolt://localhost:7687",
        username="neo4j",
        token="local-token",
        api_key="test-key",
        answer_model="answer-model",
        embedding_model="embedding-model",
        rates=None,
        graph_extraction="spacy",
        interactive_retrieval="vector",
    )
    expected_evidence = [
        {"index": 1, "source_id": "agreement.txt::chunk-0000", "text": "30 days"}
    ]

    async def index_graph(_store, _provider, contracts, passages_by_contract, *, extraction):
        assert contracts[0].title == "agreement.txt"
        assert passages_by_contract["agreement.txt"][0].text
        assert extraction == "spacy"
        return {"agreement.txt": object()}, 1.0

    async def embed_passages(_provider, passages):
        assert passages[0].contract_title == "agreement.txt"
        return {"agreement.txt": np.ones((1, 2), dtype=np.float32)}, 2.0

    async def vector_retrieve(_provider, question, passages, vectors):
        assert question.question == "What is the termination notice?"
        assert passages[0].contract_title == "agreement.txt"
        assert vectors.shape == (1, 2)
        return expected_evidence

    async def graph_retrieve(*_args):
        raise AssertionError("Gemini interactive reviews should use vector retrieval")

    async def answer(_provider, _question, evidence):
        assert evidence == expected_evidence
        return [ClauseSpan(text="30 days", confidence=0.9, citations=[1])]

    monkeypatch.setattr("contractgraph.app.OpenAICompatibleProvider", FakeProvider)
    monkeypatch.setattr("contractgraph.app.make_store", lambda _config: FakeStore())
    monkeypatch.setattr("contractgraph.app.index_graph", index_graph)
    monkeypatch.setattr("contractgraph.app.embed_passages", embed_passages)
    monkeypatch.setattr("contractgraph.app.vector_retrieve", vector_retrieve)
    monkeypatch.setattr("contractgraph.app.graph_retrieve", graph_retrieve)
    monkeypatch.setattr("contractgraph.app.answer", answer)

    result = asyncio.run(
        review_contract_text(
            "Either party may terminate with 30 days notice.",
            "agreement.txt",
            "What is the termination notice?",
            config=config,
        )
    )

    assert result["evidence"] == expected_evidence
    assert result["graph_path"] == []


def test_extract_text_supports_plain_text_formats():
    assert extract_text("contract.txt", b"Term: 12 months") == "Term: 12 months"
    assert extract_text("contract.md", b"# Term\n12 months") == "# Term\n12 months"


def test_extract_text_supports_docx(tmp_path):
    source = tmp_path / "contract.docx"
    document = Document()
    document.add_paragraph("Termination notice is 30 days.")
    document.save(source)
    assert (
        extract_text(source.name, source.read_bytes())
        == "Termination notice is 30 days."
    )


def test_extract_text_skips_ocr_for_text_pdf(monkeypatch):
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Termination notice is 30 days.")
    original_import = __import__

    def import_without_ocr(name, *args, **kwargs):
        if name == "rapidocr_onnxruntime":
            raise AssertionError("OCR should not be imported for a text PDF")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", import_without_ocr)

    assert extract_text("text.pdf", document.tobytes()) == (
        "Termination notice is 30 days."
    )


def test_extract_text_rejects_unknown_formats():
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text("contract.csv", b"term,value")


def test_extract_text_explains_scanned_or_empty_pdf():
    document = fitz.open()
    document.new_page()
    with pytest.raises(ValueError, match="even with OCR"):
        extract_text("blank.pdf", document.tobytes())


def test_extract_text_ocr_reads_scanned_pdf():
    image = Image.new("RGB", (1400, 300), (0, 240, 240))
    draw = ImageDraw.Draw(image)
    draw.text(
        (60, 90),
        "Termination notice is 30 days.",
        fill=(20, 20, 110),
        font=ImageFont.load_default(size=48),
    )
    image_bytes = BytesIO()
    image.save(image_bytes, format="PNG")

    document = fitz.open()
    page = document.new_page(width=700, height=150)
    page.insert_image(page.rect, stream=image_bytes.getvalue())

    text = extract_text("scanned.pdf", document.tobytes())
    assert "Termination notice is 30 days" in text


def test_graph_work_report_counts_relationship_outputs():
    answers = {
        "q1": {
            "contractgraph": {
                "path": ["Party -[OWES]-> Service"],
                "evidence": [{"index": 1, "text": "obligation"}],
            }
        },
        "q2": {
            "contractgraph": {
                "path": [],
                "evidence": [],
            }
        },
    }
    report = _graph_work_report(answers)
    assert report["questions_with_relationship_paths"] == 1
    assert report["questions_with_relationship_paths_fraction"] == 0.5
    assert report["mean_relationships_per_answer"] == 0.5


class FakeStore:
    def __init__(self):
        self.closed = False

    async def close(self):
        self.closed = True


class FakeProvider:
    def __init__(
        self,
        *,
        usage,
        answer_model,
        embedding_model,
        api_key,
        base_url=None,
        concurrency=None,
    ):
        self.usage = usage
        self.answer_model = answer_model
        self.embedding_model = embedding_model
        self.api_key = api_key
        self.base_url = base_url
        self.concurrency = concurrency

    async def embed(self, texts):
        self.usage.add_embedding(10 * len(texts))
        return [[1.0, 0.0] for _ in texts]


def test_report_amortizes_index_cost_and_records_per_question_evidence(
    monkeypatch, tmp_path
):
    contract = Contract("agreement.txt", ("The term is two years.",))
    question = ClauseQuestion(
        "agreement__Term",
        "agreement.txt",
        "Highlight the contract term.",
        ("two years",),
    )
    test_set = CuadTestSet((contract,), (question,))
    store = FakeStore()

    monkeypatch.setattr("contractgraph.evaluate.OpenAICompatibleProvider", FakeProvider)
    def make_store(config):
        assert config.uri == "bolt://localhost:17687"
        return store

    monkeypatch.setattr("contractgraph.evaluate.make_store", make_store)

    async def index_graph(
        index_store, provider, contracts, passages_by_contract, *, extraction
    ):
        assert index_store is store
        assert contracts == [contract]
        assert passages_by_contract["agreement.txt"][0].text == contract.paragraphs[0]
        assert extraction == "llm"
        provider.usage.add_llm(1000, 100)
        return {"agreement.txt": object()}, 30.0

    async def embed_passages(provider, passages):
        provider.usage.add_embedding(300)
        return {"agreement.txt": np.ones((len(passages), 2), dtype=np.float32)}, 20.0

    async def graph_retrieve(graph, question):
        assert graph is not None
        assert question.question == "Highlight the contract term."
        return (
            [{"index": 1, "source_id": "agreement.txt", "text": "The term is two years."}],
            ["Agreement -[HAS_TERM]-> Two years"],
        )

    async def vector_retrieve(provider, question, passages, vectors):
        assert question.question == "Highlight the contract term."
        assert len(passages) == vectors.shape[0]
        await provider.embed(["query"])
        return [
            {
                "index": 1,
                "source_id": "agreement.txt::chunk-0000",
                "text": "The term is two years.",
            }
        ]

    async def answer(provider, question, evidence, relationship_path=None):
        assert question.question == "Highlight the contract term."
        assert evidence
        if relationship_path is not None:
            assert relationship_path == ["Agreement -[HAS_TERM]-> Two years"]
        provider.usage.add_llm(100, 20)
        return [ClauseSpan(text="two years", confidence=0.9, citations=[1])]

    monkeypatch.setattr("contractgraph.evaluate.index_graph", index_graph)
    monkeypatch.setattr("contractgraph.evaluate.embed_passages", embed_passages)
    monkeypatch.setattr("contractgraph.evaluate.graph_retrieve", graph_retrieve)
    monkeypatch.setattr("contractgraph.evaluate.vector_retrieve", vector_retrieve)
    monkeypatch.setattr("contractgraph.evaluate.answer", answer)

    config = EngineConfig(
        uri="bolt://localhost:17687",
        username="neo4j",
        token="token",
        api_key="key",
        answer_model="answer-model",
        embedding_model="embedding-model",
        rates=CostRates(2.0, 4.0, 1.0),
    )
    output = tmp_path / "report.json"
    report = asyncio.run(
        run_evaluation(test_set=test_set, config=config, output_path=output)
    )

    graph = report["systems"]["contractgraph"]
    vector = report["systems"]["vector_rag"]
    assert graph["metrics"]["top_prediction_accuracy"] == 1
    assert graph["index_cost_usd"] == pytest.approx(0.0024)
    assert vector["index_cost_usd"] == pytest.approx(0.0003)
    assert report["answers"]["agreement__Term"]["contractgraph"]["path"]
    assert report["answers"]["agreement__Term"]["vector_rag"]["evidence"]
    assert graph["mean_cost_per_question_usd"] >= graph["index_cost_usd"]
    assert output.is_file()
    assert store.closed
