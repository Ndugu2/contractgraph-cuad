from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CUAD_ARCHIVE_URL = (
    "https://github.com/The-Atticus-Project/cuad/raw/refs/heads/main/data.zip"
)
CUAD_ARCHIVE_SHA256 = "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a"


@dataclass(frozen=True)
class Contract:
    title: str
    paragraphs: tuple[str, ...]


@dataclass(frozen=True)
class ClauseQuestion:
    question_id: str
    contract_title: str
    question: str
    answers: tuple[str, ...]


@dataclass(frozen=True)
class CuadTestSet:
    contracts: tuple[Contract, ...]
    questions: tuple[ClauseQuestion, ...]


def _archive_path(cache_dir: Path | None = None) -> Path:
    root = cache_dir or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return root / "contractgraph-cuad" / "data.zip"


def _valid_archive(path: Path) -> bool:
    if not path.is_file():
        return False
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest == CUAD_ARCHIVE_SHA256


def download_archive(cache_dir: Path | None = None) -> Path:
    path = _archive_path(cache_dir)
    if _valid_archive(path):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        request = urllib.request.Request(
            CUAD_ARCHIVE_URL, headers={"User-Agent": "ContractGraph-CUAD/0.1"}
        )
        with urllib.request.urlopen(request, timeout=60) as response, temp_path.open(
            "wb"
        ) as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        digest = hashlib.sha256(temp_path.read_bytes()).hexdigest()
        if digest != CUAD_ARCHIVE_SHA256:
            raise ValueError(
                "CUAD archive checksum mismatch; the upstream benchmark archive "
                "may have changed. Refusing to evaluate an unpinned dataset."
            )
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path


def _from_payload(payload: dict[str, Any]) -> CuadTestSet:
    contracts: list[Contract] = []
    questions: list[ClauseQuestion] = []
    for item in payload["data"]:
        title = item["title"]
        paragraphs = tuple(
            paragraph["context"] for paragraph in item["paragraphs"]
        )
        contracts.append(Contract(title=title, paragraphs=paragraphs))
        for paragraph in item["paragraphs"]:
            for qa in paragraph["qas"]:
                questions.append(
                    ClauseQuestion(
                        question_id=qa["id"],
                        contract_title=title,
                        question=qa["question"],
                        answers=tuple(
                            answer["text"] for answer in qa.get("answers", [])
                        ),
                    )
                )
    return CuadTestSet(tuple(contracts), tuple(questions))


def load_test_set(cache_dir: Path | None = None) -> CuadTestSet:
    """Load the official CUAD test.json from the checksum-pinned Atticus archive."""
    archive_path = download_archive(cache_dir)
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open("test.json") as source:
            payload = json.load(source)
    return _from_payload(payload)


def load_test_payload(payload: dict[str, Any]) -> CuadTestSet:
    """Parse CUAD's SQuAD-style structure; kept separate for fixture-based tests."""
    return _from_payload(payload)
