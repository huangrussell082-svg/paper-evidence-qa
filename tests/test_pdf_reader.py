from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from src.pdf_reader import extract_pages


class PdfReaderTests(unittest.TestCase):
    @patch("src.pdf_reader.PdfReader")
    def test_extracts_text_and_preserves_physical_page_numbers(self, reader_class):
        first_page = Mock()
        first_page.extract_text.return_value = "First page"
        blank_page = Mock()
        blank_page.extract_text.return_value = None
        reader_class.return_value.pages = [first_page, blank_page]
        pdf_path = Path("example.pdf")

        pages = extract_pages(pdf_path)

        reader_class.assert_called_once_with(pdf_path)
        self.assertEqual(
            pages,
            [
                {"page_number": 1, "text": "First page"},
                {"page_number": 2, "text": ""},
            ],
        )

    @patch("src.pdf_reader.PdfReader")
    def test_returns_empty_list_for_pdf_without_pages(self, reader_class):
        reader_class.return_value.pages = []

        self.assertEqual(extract_pages(Path("empty.pdf")), [])


if __name__ == "__main__":
    unittest.main()
