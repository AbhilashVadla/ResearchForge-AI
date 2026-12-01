import json
from functools import lru_cache
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np

INDEX_DIR = Path("data/indexes")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def chunk_pages(pages: list[dict], size: int = 120, overlap: int = 25) -> list[dict]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Invalid chunk size or overlap.")
    chunks = []
    for page in pages:
        words = page["text"].split()
        for start in range(0, len(words), size - overlap):
            chunks.append({
                "id": len(chunks) + 1,
                "page": page["page"],
                "text": " ".join(words[start:start + size]),
            })
            if start + size >= len(words):
                break
    return chunks


@lru_cache(maxsize=1)
def embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    return np.asarray(
        embedding_model().encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        ),
        dtype=np.float32,
    )


def index_document(filename: str, pages: list[dict]) -> tuple[str, int]:
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError("No extractable text found. Scanned PDFs require OCR.")
    if len(chunks) > 5000:
        raise ValueError("Document exceeds the 5,000 chunk limit.")
    vectors = embed([chunk["text"] for chunk in chunks])
    document_id = str(uuid4())
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    path = INDEX_DIR / f"{document_id}.json"
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps({
            "filename": filename,
            "embedding_model": EMBEDDING_MODEL,
            "chunks": chunks,
            "vectors": vectors.tolist(),
        }), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return document_id, len(chunks)


def load_document(document_id: UUID) -> dict:
    return json.loads(
        (INDEX_DIR / f"{document_id}.json").read_text(encoding="utf-8")
    )


def retrieve(document: dict, question: str, top_k: int = 5) -> list[dict]:
    import faiss

    if document["embedding_model"] != EMBEDDING_MODEL:
        raise ValueError("Embedding model changed. Upload the PDF again.")
    vectors = np.ascontiguousarray(document["vectors"], dtype=np.float32)
    query = np.ascontiguousarray(embed([question]), dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    scores, positions = index.search(query, min(top_k, len(vectors)))
    return [
        {**document["chunks"][int(i)], "score": float(score)}
        for score, i in zip(scores[0], positions[0])
        if i >= 0
    ]
