import copy
import unittest

from src.chunker import chunk_pages
from src.document_sections import exclude_bibliography


class BibliographySectionTests(unittest.TestCase):
    def test_removes_embedded_heading_and_reference_pages_but_keeps_appendix(self):
        pages = [
            {"page_number": 11, "text": "Preprint.\nEthics statement.\nREFERENCES\nAuthor citation."},
            {"page_number": 12, "text": "More citations, 2024.\n12"},
            {"page_number": 16, "text": "Preprint.\nAPPENDIX\nAdditional method detail."},
        ]
        before = copy.deepcopy(pages)
        filtered = exclude_bibliography(pages)
        self.assertEqual(filtered[0]["text"], "Preprint.\nEthics statement.")
        self.assertEqual(filtered[1]["text"], "")
        self.assertIn("Additional method detail.", filtered[2]["text"])
        self.assertEqual([p["page_number"] for p in filtered], [11, 12, 16])
        self.assertEqual(pages, before)

    def test_body_word_references_and_contents_entries_are_preserved(self):
        pages = [{"page_number": 1, "text": "This method references earlier work.\nReferences .... 10\nBody evidence."}]
        self.assertEqual(exclude_bibliography(pages), pages)

    def test_standalone_references_in_a_contents_page_does_not_cut_the_body(self):
        pages = [
            {"page_number": 1, "text": "Table of Contents\nReferences\nAppendix"},
            {"page_number": 2, "text": "Main method evidence."},
        ]
        self.assertEqual(exclude_bibliography(pages), pages)

    def test_numbered_and_letter_spaced_headings_are_recognized(self):
        for heading in ["7 REFERENCES", "R E F E R E N C E S", "Bibliography", "Works Cited"]:
            with self.subTest(heading=heading):
                pages = [{"page_number": 1, "text": "Body.\n" + heading + "\nCitation."}]
                self.assertEqual(exclude_bibliography(pages)[0]["text"], "Body.")

    def test_lettered_appendix_resumes_after_bibliography(self):
        pages = [
            {"page_number": 10, "text": "References\nCitation."},
            {"page_number": 14, "text": "A Additional Experimental Setups\nMethod appendix."},
            {"page_number": 15, "text": "Appendix results."},
        ]
        filtered = exclude_bibliography(pages)
        self.assertIn("Method appendix.", filtered[1]["text"])
        self.assertIn("Appendix results.", filtered[2]["text"])

    def test_numbered_appendix_can_resume_on_same_page(self):
        pages = [{"page_number": 7, "text": "Body.\nReferences\nCitation.\n7 Appendix\nNew evidence."}]
        filtered = exclude_bibliography(pages)[0]["text"]
        self.assertNotIn("Citation.", filtered)
        self.assertIn("7 Appendix\nNew evidence.", filtered)

    def test_reference_author_initials_do_not_end_bibliography(self):
        pages = [{"page_number": 9, "text": "References\nA. Author, B. Author. 2024. Work.\nCitation continuation."}]
        self.assertEqual(exclude_bibliography(pages)[0]["text"], "")

    def test_chunking_uses_filtered_text_and_preserves_physical_page_numbers(self):
        pages = [
            {"page_number": 3, "text": "Body evidence.\nReferences\nCitation."},
            {"page_number": 4, "text": "More references."},
            {"page_number": 8, "text": "Appendix A\nAppendix evidence."},
        ]
        chunks = chunk_pages(pages)
        self.assertEqual([c["page_number"] for c in chunks], [3, 8])
        self.assertNotIn("Citation.", " ".join(c["text"] for c in chunks))
        self.assertIn("Appendix evidence.", chunks[1]["text"])


if __name__ == "__main__":
    unittest.main()
