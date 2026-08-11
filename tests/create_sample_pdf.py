import fitz

pdf = fitz.open()

page = pdf.new_page()

page.insert_text(
    (72, 72),
    "ResearchForge AI is an intelligent research assistant."
)

pdf.save("tests/sample_data/sample.pdf")

pdf.close()