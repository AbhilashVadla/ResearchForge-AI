from uuid import uuid4

import fitz
import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services import rag_service, llm_service

client = TestClient(app)


def test_chunking():
    chunks = rag_service.chunk_pages(
        [{"page": 2, "text": "one two three four five six"}],
        size=4, overlap=1,
    )
    assert [c["text"] for c in chunks] == ["one two three four", "four five six"]
    assert all(c["page"] == 2 for c in chunks)


def fake_embed(texts):
    return np.asarray([
        [1.0, 0.0] if "solar" in text.lower() else [0.0, 1.0]
        for text in texts
    ], dtype=np.float32)


def test_upload_search_and_ask(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_service, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(rag_service, "embed", fake_embed)
    monkeypatch.setattr(llm_service, "generate_answer",
                        lambda question, sources: "Solar energy [Source 1].")
    with fitz.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Solar energy is renewable.")
        pdf.new_page().insert_text((72, 72), "Coal is a fossil fuel.")
        payload = pdf.tobytes()
    response = client.post("/documents/upload",
                           files={"file": ("../sample.pdf", payload, "application/pdf")})
    assert response.status_code == 200
    result = response.json()
    assert result["filename"] == "sample.pdf"
    assert result["chunk_count"] == 2
    document_id = result["document_id"]
    body = {"question": "What is solar energy?", "top_k": 1}
    response = client.post(f"/documents/{document_id}/search", json=body)
    assert response.status_code == 200
    assert response.json()["sources"][0]["page"] == 1
    response = client.post(f"/documents/{document_id}/ask", json=body)
    assert response.status_code == 200
    assert response.json()["answer"] == "Solar energy [Source 1]."


def test_invalid_upload_and_missing_document():
    assert client.post("/documents/upload", files={
        "file": ("bad.pdf", b"not a PDF", "application/pdf")
    }).status_code == 422
    assert client.post(f"/documents/{uuid4()}/search",
                       json={"question": "test"}).status_code == 404
