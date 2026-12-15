from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import sys
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from .app import review_contract
from .engine import llm_provider_from_environment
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
    subparsers.add_parser(
        "preflight",
        help="check local credentials and HydraDB connectivity before evaluation",
    )
    return parser


def _preflight() -> dict[str, object]:
    provider = llm_provider_from_environment()
    rate_prefix = "GEMINI" if provider == "gemini" else "OPENAI"
    key_names = (
        ("GEMINI_API_KEY", "OPENAI_API_KEY")
        if provider == "gemini"
        else ("OPENAI_API_KEY",)
    )
    missing = [
        key
        for key, value in (
            ("HYDRADB_TOKEN", os.environ.get("HYDRADB_TOKEN")),
            (
                "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY",
                next((os.environ.get(name) for name in key_names if os.environ.get(name)), None),
            ),
            (
                f"{rate_prefix}_INPUT_USD_PER_MILLION",
                os.environ.get(f"{rate_prefix}_INPUT_USD_PER_MILLION"),
            ),
            (
                f"{rate_prefix}_OUTPUT_USD_PER_MILLION",
                os.environ.get(f"{rate_prefix}_OUTPUT_USD_PER_MILLION"),
            ),
            (
                f"{rate_prefix}_EMBEDDING_USD_PER_MILLION",
                os.environ.get(f"{rate_prefix}_EMBEDDING_USD_PER_MILLION"),
            ),
        )
        if not value
    ]
    uri = os.environ.get("HYDRADB_URI", "bolt://127.0.0.1:7687")
    parsed = urlparse(uri)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 7687
    hydradb_reachable = False
    hydradb_error = ""
    try:
        with socket.create_connection((host, port), timeout=3):
            hydradb_reachable = True
    except OSError as exc:
        hydradb_error = str(exc)
    return {
        "ready": not missing and hydradb_reachable,
        "missing_environment": missing,
        "hydradb": {
            "uri": uri,
            "reachable": hydradb_reachable,
            "error": hydradb_error or None,
        },
    }


def main() -> None:
    load_dotenv()
    args = build_parser().parse_args()
    try:
        if args.command == "preflight":
            result = _preflight()
            suffix = ""
        elif args.command == "eval":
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
    if args.command == "preflight" and not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
