import asyncio
import csv
import io
import tarfile

import pytest

from contractgraph.engine import EngineConfig
from contractgraph.procurement import (
    AnalysisSummary,
    SQLPlan,
    _run_read_only_query,
    analyze_procurement_dataset,
    import_procurement_archive,
)


def _archive_bytes() -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        for name, rows in (
            ("full/main.csv", [["id", "ocid", "buyer_name"], ["r1", "ocid-1", "Buyer A"]]),
            (
                "full/contracts.csv",
                [["id", "title", "value_amount", "value_currency", "main_ocid", "main_id"],
                 ["c1", "Road works", "1250", "UGX", "ocid-1", "r1"]],
            ),
        ):
            content = io.StringIO()
            csv.writer(content).writerows(rows)
            data = content.getvalue().encode()
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return output.getvalue()


def test_import_archive_loads_tables_and_allows_aggregate_queries():
    dataset = import_procurement_archive(_archive_bytes())
    try:
        assert dataset.table_counts == {"main": 1, "contracts": 1}
        columns, rows, truncated = _run_read_only_query(
            dataset,
            "SELECT COUNT(*) AS contract_count, SUM(CAST(value_amount AS REAL)) AS value "
            "FROM contracts",
        )
        assert columns == ["contract_count", "value"]
        assert rows == [[1, 1250.0]]
        assert not truncated
    finally:
        dataset.close()


def test_dataset_queries_cannot_read_other_tables_or_write():
    dataset = import_procurement_archive(_archive_bytes())
    try:
        with pytest.raises(ValueError):
            _run_read_only_query(dataset, "SELECT * FROM sqlite_master")
        with pytest.raises(ValueError, match="read-only SELECT"):
            _run_read_only_query(dataset, "DELETE FROM main")
    finally:
        dataset.close()


def test_archive_requires_main_release_table():
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        data = b"id,title\n1,example\n"
        member = tarfile.TarInfo("full/contracts.csv")
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))

    with pytest.raises(ValueError, match="full/main.csv"):
        import_procurement_archive(output.getvalue())


def test_analysis_summarizes_query_rows_with_validated_citations(monkeypatch):
    class FakeProvider:
        def __init__(self, **_kwargs):
            pass

        async def generate(self, *, output, **_kwargs):
            if output is SQLPlan:
                return SQLPlan(
                    sql="SELECT buyer_name, COUNT(*) AS releases FROM main GROUP BY buyer_name"
                )
            return AnalysisSummary(
                summary="Buyer A has one release.",
                citations=[1],
            )

    monkeypatch.setattr(
        "contractgraph.procurement.OpenAICompatibleProvider", FakeProvider
    )
    config = EngineConfig(
        uri="",
        username="",
        token="",
        api_key="test-key",
        answer_model="test-model",
        embedding_model="test-embedding-model",
        rates=None,
    )
    dataset = import_procurement_archive(_archive_bytes())
    try:
        result = asyncio.run(
            analyze_procurement_dataset(dataset, "Summarize releases by buyer", config=config)
        )
        assert result["summary"] == "Buyer A has one release."
        assert result["rows"] == [{"buyer_name": "Buyer A", "releases": 1}]
        assert result["citations"] == [1]
    finally:
        dataset.close()
