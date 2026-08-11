from backend.app.services.document_service import extract_text_from_pdf


def test_extract_text_from_pdf():
    file_path = "tests/sample_data/sample.pdf"

    text = extract_text_from_pdf(file_path)

    assert "ResearchForge AI is an intelligent research assistant." in text