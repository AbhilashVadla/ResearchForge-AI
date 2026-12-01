import fitz

from backend.app.services.document_service import extract_text_from_pdf


def test_extract_text_from_pdf(tmp_path):
    path = tmp_path / "sample.pdf"
    expected = "ResearchForge AI is an intelligent research assistant."
    with fitz.open() as pdf:
        pdf.new_page().insert_text((72, 72), expected)
        pdf.save(path)
    assert expected in extract_text_from_pdf(str(path))
