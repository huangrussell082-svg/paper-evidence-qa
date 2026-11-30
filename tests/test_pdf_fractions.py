from io import BytesIO
import unittest

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src.pdf_fractions import extract_text_and_fractions, restore_fraction_notation


def _test_page():
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }),
        }),
    })
    contents = DecodedStreamObject()
    contents.set_data(br"""
BT /F1 10 Tf 1 0 0 1 76 500 Tm (score =) Tj ET
BT /F1 10 Tf 1 0 0 1 169 507 Tm (p\(A\)) Tj ET
150 502 m 212 502 l S
BT /F1 10 Tf 1 0 0 1 150 493 Tm (p\(A\)+p\(B\)) Tj ET
BT /F1 10 Tf 1 0 0 1 103 108 Tm (Measurements on this page) Tj ET
103 103 m 228 103 l S
BT /F1 10 Tf 1 0 0 1 103 94 Tm (1 Contact the author.) Tj ET
""")
    page.replace_contents(contents)
    buffer = BytesIO()
    writer.write(buffer)
    buffer.seek(0)
    return PdfReader(buffer).pages[0]


class PdfFractionTests(unittest.TestCase):
    def test_preserves_equation_and_ignores_footnote_rule(self):
        page = _test_page()
        original, fractions = extract_text_and_fractions(page)
        self.assertEqual(original, page.extract_text())
        self.assertEqual(fractions, {"p(A) p(A)+p(B)": "(p(A))/(p(A)+p(B))"})

    def test_applies_only_the_complete_span_on_the_original_page(self):
        full = "score = p(A) p(A)+p(B)"
        evidence = [
            {"page_number": 2, "chunk_index": 1, "text": full},
            {"page_number": 2, "chunk_index": 2, "text": "score = p(A)"},
            {"page_number": 3, "chunk_index": 1, "text": full},
        ]
        rendered = restore_fraction_notation(evidence, {2: {"p(A) p(A)+p(B)": "(p(A))/(p(A)+p(B))"}})
        self.assertEqual(rendered[0], {**evidence[0], "text": "score = (p(A))/(p(A)+p(B))"})
        self.assertEqual(rendered[1:], evidence[1:])
        self.assertEqual(evidence[0]["text"], full)
