"""FastAPI application entry point for IP-SAKTI Sahayak."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.models import (
    CorpusDocumentSummary,
    CustomDocumentRequest,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from app.rag.pipeline import SahayakRAGPipeline

app = FastAPI(
    title="IP-SAKTI Sahayak",
    description="Multilingual, source-cited, hallucination-controlled RAG assistant for Ayurveda IP and regulatory guidance.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = SahayakRAGPipeline(settings)

if settings.static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    index_path = settings.static_dir / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend UI not found")
    return FileResponse(index_path)


@app.get("/showcase", include_in_schema=False)
def serve_showcase() -> FileResponse:
    showcase_path = settings.static_dir / "showcase.html"
    if not showcase_path.exists():
        raise HTTPException(status_code=404, detail="Showcase UI not found")
    return FileResponse(showcase_path)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    docs = pipeline.list_documents()
    return HealthResponse(
        status="ok",
        active_provider=settings.active_provider(),
        total_documents=len(docs),
        total_chunks=len(pipeline.chunks),
        supported_languages=["en", "hi", "hi-latn (Hinglish)", "bilingual"],
        available_jurisdictions=pipeline.available_jurisdictions(),
        available_regimes=pipeline.available_regimes(),
    )


@app.get("/api/corpus", response_model=list[CorpusDocumentSummary])
def get_corpus() -> list[CorpusDocumentSummary]:
    return pipeline.list_documents()


@app.post("/api/query", response_model=QueryResponse)
def query_rag(req: QueryRequest) -> QueryResponse:
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    return pipeline.query(req)


@app.post("/api/ingest", response_model=IngestResponse)
def ingest_document(req: CustomDocumentRequest) -> IngestResponse:
    return pipeline.ingest_custom_document(req)


@app.post("/api/ingest-file", response_model=IngestResponse)
async def ingest_uploaded_file(
    file: UploadFile = File(...),
    title: str = Form(""),
    jurisdiction: str = Form("Custom / User-Uploaded"),
    regime: str = Form("Custom Regulatory Document"),
    authority: str = Form("User Provided"),
    section_ref: str = Form("Uploaded Clause"),
) -> IngestResponse:
    filename = file.filename or "uploaded.txt"
    ext = Path(filename).suffix.lower()
    if ext not in {".txt", ".md", ".json"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload .txt, .md, or .json files.",
        )
    raw_bytes = await file.read()
    try:
        text_content = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text_content = raw_bytes.decode("latin-1")

    if ext == ".json":
        try:
            parsed = json.loads(text_content)
            if isinstance(parsed, dict) and "clauses" in parsed:
                text_content = "\n\n".join(
                    f"{c.get('section_ref', '')}: {c.get('text', '')}"
                    for c in parsed.get("clauses", [])
                )
            else:
                text_content = json.dumps(parsed, ensure_ascii=False, indent=2)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON file: {exc}") from exc

    if len(text_content.strip()) < 20:
        raise HTTPException(status_code=400, detail="Uploaded file contains insufficient text (min 20 chars).")

    doc_title = title.strip() or Path(filename).stem.replace("_", " ").title()
    req = CustomDocumentRequest(
        title=doc_title,
        jurisdiction=jurisdiction,
        regime=regime,
        authority=authority,
        section_ref=section_ref,
        content=text_content,
    )
    return pipeline.ingest_custom_document(req)
