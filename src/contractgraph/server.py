from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from openai import APIError
from pydantic import BaseModel, Field
from selfgraph.errors import ExtractionError

from .app import review_contract_text, review_document_set
from .extraction import extract_text
from .llm import ProviderRequestError, provider_error_detail
from .procurement import (
    MAX_ARCHIVE_BYTES,
    ProcurementDataset,
    analyze_procurement_dataset,
    import_procurement_archive,
)


class ReviewRequest(BaseModel):
    contract_name: str = Field(default="Uploaded contract", max_length=255)
    contract_text: str = Field(min_length=1, max_length=1_000_000)
    question: str = Field(min_length=1, max_length=2_000)


class DatasetQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class ContractRevision(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    effective_date: str = Field(min_length=1, max_length=40)
    text: str = Field(min_length=1, max_length=1_000_000)


class DocumentHistoryRequest(BaseModel):
    documents: list[ContractRevision] = Field(min_length=2, max_length=12)
    question: str = Field(min_length=1, max_length=2000)


@asynccontextmanager
async def lifespan(application: FastAPI):
    yield
    dataset: ProcurementDataset | None = application.state.procurement_dataset
    if dataset is not None:
        dataset.close()


app = FastAPI(title="ContractGraph API", lifespan=lifespan)
app.state.procurement_dataset = None
app.state.dataset_lock = asyncio.Lock()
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


@app.post("/api/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict:
    filename = (file.filename or "").lower()
    if not filename.endswith((".tar.gz", ".tgz")):
        raise HTTPException(status_code=400, detail="Dataset archive must be .tar.gz or .tgz")
    content = await file.read(MAX_ARCHIVE_BYTES + 1)
    if len(content) > MAX_ARCHIVE_BYTES:
        raise HTTPException(status_code=400, detail="Dataset archive exceeds the 100 MiB upload limit")
    try:
        async with app.state.dataset_lock:
            dataset = await asyncio.to_thread(import_procurement_archive, content)
            previous: ProcurementDataset | None = app.state.procurement_dataset
            app.state.procurement_dataset = dataset
            if previous is not None:
                previous.close()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "table_counts": dataset.table_counts,
        "total_records": sum(dataset.table_counts.values()),
    }


@app.post("/api/dataset/ask")
async def ask_dataset(request: DatasetQuestion) -> dict:
    async with app.state.dataset_lock:
        dataset: ProcurementDataset | None = app.state.procurement_dataset
        if dataset is None:
            raise HTTPException(status_code=409, detail="Upload a procurement dataset first")
        try:
            return await analyze_procurement_dataset(dataset, request.question)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (ProviderRequestError, APIError) as exc:
            detail = str(exc)
            if isinstance(exc, APIError):
                detail = provider_error_detail(exc.body, detail)
            raise HTTPException(
                status_code=502, detail=f"AI provider request failed: {detail}"
            ) from exc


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


@app.post("/api/review/history")
async def review_history(request: DocumentHistoryRequest) -> dict:
    try:
        return await review_document_set(
            [document.model_dump() for document in request.documents],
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
