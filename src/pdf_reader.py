from pathlib import Path

from pypdf import PdfReader

from src.pdf_fractions import extract_text_and_fractions


def extract_pages(pdf_path: Path, *, include_fractions: bool = False) -> list[dict]:
    """Extract text from a PDF while preserving page numbers."""
    reader = PdfReader(pdf_path)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        if include_fractions:
            text, fractions = extract_text_and_fractions(page)
        else:
            text, fractions = page.extract_text() or "", {}
        record = {"page_number": page_number, "text": text}
        if fractions:
            record["fractions"] = fractions
        pages.append(record)

    return pages