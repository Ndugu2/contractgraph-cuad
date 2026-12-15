from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from openai import APIError
from pydantic import BaseModel, Field
from selfgraph.errors import ExtractionError

from .app import review_contract_text
from .extraction import extract_text
from .llm import ProviderRequestError, provider_error_detail


class ReviewRequest(BaseModel):
    contract_name: str = Field(default="Uploaded contract")
    contract_text: str
    question: str


app = FastAPI(title="ContractGraph API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)) -> dict[str, str]:
    try:
        text = extract_text(file.filename or "contract", await file.read())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "contract_name": (file.filename or "Uploaded contract").rsplit(".", 1)[0],
        "contract_text": text,
    }


@app.post("/api/review")
async def review(request: ReviewRequest) -> dict:
    try:
        return await review_contract_text(
            request.contract_text,
            request.contract_name,
            request.question,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (ExtractionError, ProviderRequestError, APIError) as exc:
        detail = str(exc)
        if isinstance(exc, APIError):
            detail = provider_error_detail(exc.body, detail)
        raise HTTPException(
            status_code=502, detail=f"AI provider request failed: {detail}"
        ) from exc


frontend_dir = os.environ.get("CONTRACTGRAPH_FRONTEND_DIR", "").strip()
if frontend_dir:
    static_dir = Path(frontend_dir)
    if not static_dir.is_dir():
        raise RuntimeError(f"Frontend build directory does not exist: {static_dir}")
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")
