from __future__ import annotations

from dataclasses import dataclass

from .dataset import Contract


@dataclass(frozen=True)
class Passage:
    passage_id: str
    contract_title: str
    text: str


def split_contract(contract: Contract, words_per_chunk: int = 400, overlap: int = 60) -> list[Passage]:
    if words_per_chunk < 1 or overlap < 0 or overlap >= words_per_chunk:
        raise ValueError("chunk size must be positive and overlap smaller than chunk size")
    words = " ".join(contract.paragraphs).split()
    passages: list[Passage] = []
    step = words_per_chunk - overlap
    for start in range(0, len(words), step):
        if start and len(words) - start <= overlap:
            break
        text = " ".join(words[start : start + words_per_chunk])
        if not text:
            continue
        passages.append(
            Passage(
                passage_id=f"{contract.title}::chunk-{len(passages):04d}",
                contract_title=contract.title,
                text=text,
            )
        )
    return passages
