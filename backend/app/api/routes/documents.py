from uuid import UUID

import fitz
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from backend.app.services.document_service import extract_pages
from backend.app.services import rag_service, llm_service

router = APIRouter()
MAX_UPLOAD = 10 * 1024 * 1024


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)


@router.post("/upload")
def upload_document(file: UploadFile = File(...)):
    filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(415, "Only PDF files are supported.")
    payload = file.file.read(MAX_UPLOAD + 1)
    if len(payload) > MAX_UPLOAD:
        raise HTTPException(413, "Maximum upload size is 10 MB.")
    if not payload.startswith(b"%PDF-"):
        raise HTTPException(422, "Invalid PDF file.")
    try:
        pages = extract_pages(payload)
    except (ValueError, fitz.FileDataError, RuntimeError) as exc:
        raise HTTPException(422, "Cannot read PDF: " + str(exc)) from exc
    try:
        document_id, chunk_count = rag_service.index_document(filename, pages)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {
        "filename": filename,
        "message": "File uploaded successfully",
        "document_id": document_id,
        "chunk_count": chunk_count,
        "text": "".join(page["text"] for page in pages),
    }


def get_sources(document_id: UUID, request: Question):
    question = request.question.strip()
    if not question:
        raise HTTPException(422, "Question cannot be blank.")
    try:
        document = rag_service.load_document(document_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Document not found.") from exc
    try:
        sources = rag_service.retrieve(document, question, request.top_k)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return document, question, sources


@router.post("/{document_id}/search")
def search_document(document_id: UUID, request: Question):
    document, _, sources = get_sources(document_id, request)
    return {"filename": document["filename"], "sources": sources}


@router.post("/{document_id}/ask")
def ask_document(document_id: UUID, request: Question):
    document, question, sources = get_sources(document_id, request)
    try:
        answer = llm_service.generate_answer(question, sources)
    except llm_service.LLMConfigurationError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, "AI provider request failed.") from exc
    return {"filename": document["filename"], "answer": answer, "sources": sources}
