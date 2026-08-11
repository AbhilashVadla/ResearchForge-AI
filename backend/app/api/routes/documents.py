from fastapi import APIRouter, UploadFile, File
from pathlib import Path

from backend.app.services.document_service import extract_text_from_pdf

router = APIRouter()

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    file_path = UPLOAD_DIR / file.filename

    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    text = extract_text_from_pdf(str(file_path))

    return {
        "filename": file.filename,
        "message": "File uploaded successfully",
        "text": text
    }