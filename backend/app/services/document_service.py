import fitz


def extract_text_from_pdf(file_path: str) -> str:
    with fitz.open(file_path) as document:
        return "".join(page.get_text() for page in document)


def extract_pages(pdf_bytes: bytes) -> list[dict]:
    with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")
        if document.page_count > 200:
            raise ValueError("PDFs must contain at most 200 pages.")
        return [
            {"page": i + 1, "text": page.get_text()}
            for i, page in enumerate(document)
        ]
