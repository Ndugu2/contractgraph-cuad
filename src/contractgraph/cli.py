from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from .app import review_contract
from .evaluate import run_evaluation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="contractgraph",
        description="Evaluate citation-grounded HydraDB graph retrieval against vector RAG on CUAD.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    evaluate = subparsers.add_parser("eval", help="run the official CUAD test split")
    evaluate.add_argument(
        "--limit-questions",
        type=int,
        default=0,
        help="evaluate the first N questions as a smoke run; 0 evaluates the full split",
    )
    evaluate.add_argument(
        "--output",
        type=Path,
        default=Path("results/cuad-evaluation.json"),
        help="JSON report destination",
    )
    ask = subparsers.add_parser(
        "ask", help="review a local contract and return cited clause evidence"
    )
    ask.add_argument("--contract", type=Path, required=True, help="UTF-8 contract text file")
    ask.add_argument("--question", required=True, help="question to ask about the contract")
    return parser


def main() -> None:
    load_dotenv()
    args = build_parser().parse_args()
    try:
        if args.command == "eval":
            report = asyncio.run(
                run_evaluation(
                    limit_questions=args.limit_questions,
                    output_path=args.output,
                )
            )
            result = report["systems"]
            suffix = f"Full report: {args.output}"
        else:
            result = asyncio.run(review_contract(args.contract, args.question))
            suffix = ""
    except Exception as exc:
        print(f"contractgraph: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if suffix:
        print(suffix)


if __name__ == "__main__":
    main()
