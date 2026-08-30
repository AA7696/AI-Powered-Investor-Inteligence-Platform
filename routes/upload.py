"""The /upload endpoint: accept a PDF, ingest it, and extract its metrics."""

import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, UploadFile

from config import settings
from database.metrics_db import create_table, get_connection, save_metrics
from ingestion.chunker import chunk_markdown
from ingestion.pdf_to_markdown import load_markdown
from rag.extraction import extract_metrics
from vectorstore.chroma_store import upsert_chunks

router = APIRouter()


def parse_company_year(filename):
    """Work out the company and year from a name like '2024_Apple.pdf'.

    Falls back to the bare filename and year 0 if the pattern does not match.
    """
    stem = Path(filename).stem
    match = re.match(r"^(\d{4})[_-](.+)$", stem)
    if match:
        return match.group(2).replace("_", " "), int(match.group(1))
    return stem.replace("_", " "), 0


@router.post("/upload")
async def upload(file: UploadFile, request: Request):
    """Save an uploaded PDF, index it, extract its KPIs, and store them."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    company, year = parse_company_year(file.filename)

    # 1. save the upload next to the other filings
    pdf_path = Path("data/raw_pdfs") / file.filename
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(await file.read())

    md_path = Path("data/markdown") / f"{pdf_path.stem}.md"

    # 2. the ingestion pipeline, exactly as ingest.py runs it
    markdown = load_markdown(str(pdf_path), str(md_path), settings.PAGES)
    docs = chunk_markdown(
        markdown, company, year, file.filename,
        settings.CHUNK_SIZE, settings.CHUNK_OVERLAP,
    )
    upsert_chunks(request.app.state.collection, docs, company, year)

    # 3. the extraction pipeline, exactly as extract.py runs it
    metrics = extract_metrics(
        request.app.state.collection, request.app.state.llm_client,
        settings.MODEL, company, year,
    )

    conn = get_connection(settings.DB_PATH)
    try:
        create_table(conn)
        save_metrics(conn, company, year, metrics)
    finally:
        conn.close()

    return {
        "company": company,
        "year": year,
        "chunks": len(docs),
        "metrics": metrics.model_dump(),
    }
