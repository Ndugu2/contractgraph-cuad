# ContractGraph AI

ContractGraph AI reviews commercial contracts with SelfGraph on HydraDB and
returns clause spans with citations and extracted relationship paths. It
compares that system with vector RAG using the **same CUAD contract text,
contract-scoped questions, answer model, top-k, and maximum evidence-word
budget**.

## Benchmark and caveat

The evaluator downloads the official Atticus Project archive and uses its
`test.json` (102 contracts, 4,182 questions). The archive is checked against a
SHA-256 before use. The CUAD repository's `evaluate.py` defines multi-span
precision/recall at Jaccard 0.5, area under the precision-recall curve, and
precision at 80%/90% recall. This project also reports top-prediction accuracy
using that 0.5 match threshold, category-level scores, graph-versus-vector
deltas, and mean/median/p95/max latency.

Only each contract's text is indexed. The CUAD question annotations and gold
answers remain in the evaluator and are never passed to either retrieval or
answer-generation system. Each question retrieves only from its own contract
for both systems. A smoke run uses only the first questions and is not a
benchmark result.

## Requirements

- Python 3.10+
- Docker Desktop for the local HydraDB setup, or a reachable HydraDB endpoint
- An OpenAI or Gemini API key with access to the configured answer and embedding models
- Current per-token prices from the provider for benchmark evaluation

From the project root, install the environment and make a local configuration:

```powershell
uv sync --extra dev
Copy-Item .env.example .env
.\tools\start-hydradb.ps1
notepad .env
```

The local HydraDB script starts a loopback-only development container using
the default local token in `.env.example`. Docker Desktop must be running.
Set `LLM_PROVIDER` to `openai` or `gemini` and provide the matching API key and
model settings in `.env`. OpenAI keys go in `OPENAI_API_KEY`; Gemini keys go in
`GEMINI_API_KEY`. Keep `.env` private and do not commit it. Interactive contract
review needs the HydraDB token and selected provider's API key, but not pricing
rates. For benchmark evaluation, set all three rates for the selected provider
from its current published pricing. Indexing and embedding calls are included
in usage. One-time index cost and latency are reported separately and amortized
over evaluated questions.

Gemini's free tier has usage limits, and Google may use free-tier content to
improve its products. Avoid sending confidential contracts unless that use is
acceptable for your situation. The example uses `gemini-3.5-flash-lite`; free
usage quotas vary by project and model, and the app reports Google's quota
message if a limit is reached. With Gemini, graph extraction runs locally using
spaCy when its English model is installed, otherwise a heuristic regex pass;
Gemini is reserved for answer generation. This reduces API calls but may produce
less-complete graph relationships than LLM-based extraction.

Before evaluating, verify local setup:

```powershell
uv run python -m contractgraph.cli preflight
```

To run the interactive app after entering the API key:

```powershell
Set-Location frontend
npm install
npm run start
```

This starts the API and frontend together. Open `http://localhost:5173`.

To test and run benchmark evaluation:

```powershell
uv run python -m pytest
uv run python -m contractgraph.cli eval --limit-questions 3 --output results/smoke.json
uv run python -m contractgraph.cli eval
```

For a contract review outside the benchmark, provide a UTF-8 text file:

```powershell
uv run contractgraph ask --contract .\my-contract.txt --question "What is the termination notice period?"
```

The JSON response includes verbatim answer spans, their numbered evidence,
extracted relation paths, measured latency, token usage, and estimated cost.

`make eval` evaluates the full 4,182-question test set and writes
`results/cuad-evaluation.json`, including per-question citations, evidence,
graph paths, token usage, cost, and latency. It makes live model and embedding
calls, and re-indexes the test contracts; the smoke target is provided to check
credentials and HydraDB connectivity before committing to a full run.
Evaluation fails rather than reporting a zero cost if the provider omits token
usage from a response.

## What the comparison can establish

The report measures CUAD clause extraction performance, evidence, cost, and
latency. It does not claim that graph retrieval beats vector RAG until the
full test split has completed and produced results. CUAD tests clause
identification, not cross-document conflict reasoning; the graph-path output
is an auditable product feature, not by itself evidence of a benchmark gain.

CUAD is distributed by The Atticus Project under CC BY 4.0. Cite the dataset
paper: Hendrycks et al., *CUAD: An Expert-Annotated NLP Dataset for Legal
Contract Review*, NeurIPS 2021, https://arxiv.org/abs/2103.06268.

## React demo

The included frontend is a live local contract-review demo. It supports
contract upload, suggested questions, custom questions, highlighted clause
sections, evidence cards, and the relationship path returned by SelfGraph.

```powershell
Set-Location hackathon/contractgraph-cuad
Set-Location frontend
npm install
npm run start
```

This single command starts both the API and frontend. Press `Ctrl+C` to stop
both. Open `http://localhost:5173`. The demo is intentionally independent of
live credentials unless the API is running; configure HydraDB and the selected
LLM provider's values in `.env` before asking questions. Uploads support UTF-8
`.txt` and `.md`, PDF, `.docx`, and legacy `.doc`. Scanned PDF pages are OCRed
locally. Legacy `.doc` extraction uses `antiword` or LibreOffice when installed;
otherwise save the document as `.docx` or PDF.

## Commercial workflow

**Primary buyer:** commercial counsel, legal operations leads, and procurement
teams reviewing supplier, SaaS, NDA, and services agreements.

**Urgent workflow:** identify renewal, termination, indemnity, liability,
governing-law, confidentiality, and payment clauses across a contract set,
with every extracted span tied to source text and relationship evidence.

**Wedge:** a repeatable clause-review export for small legal teams that must
produce a first-pass review with citations. Enterprise pilots can replace the
built-in contract and static demo flow with document repositories and tenant
authentication.

**Initial pilot and pricing hypothesis:** 14-day pilot for 5 users and 100
contracts, followed by a 2,000-dollar-per-month team subscription. Validate
time saved and reviewer acceptance before scaling.

**Market evidence status:** no interviews or pilot commitments are claimed.
Use [docs/customer-discovery.md](docs/customer-discovery.md) to record source,
date, role, pain, current workflow, willingness-to-pay evidence, and next
commitment for every prospect conversation.
