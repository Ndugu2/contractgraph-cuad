from contractgraph.chunking import split_contract
from contractgraph.dataset import Contract, load_test_payload


def test_loader_keeps_gold_answers_separate_from_contract_text():
    dataset = load_test_payload(
        {
            "data": [
                {
                    "title": "agreement.txt",
                    "paragraphs": [
                        {
                            "context": "The parties agree to a two year term.",
                            "qas": [
                                {
                                    "id": "agreement__Term",
                                    "question": "Highlight the term clause.",
                                    "answers": [{"text": "two years", "answer_start": 0}],
                                }
                            ],
                        }
                    ],
                }
            ]
        }
    )

    assert dataset.contracts[0].paragraphs == (
        "The parties agree to a two year term.",
    )
    assert dataset.questions[0].answers == ("two years",)
    assert dataset.questions[0].answers[0] not in dataset.contracts[0].paragraphs[0]


def test_chunking_is_deterministic_and_overlaps_words():
    contract = Contract(
        title="contract",
        paragraphs=("one two three four five six seven eight nine ten",),
    )

    chunks = split_contract(contract, words_per_chunk=6, overlap=2)

    assert [chunk.text for chunk in chunks] == [
        "one two three four five six",
        "five six seven eight nine ten",
    ]
    assert chunks[0].passage_id != chunks[1].passage_id
