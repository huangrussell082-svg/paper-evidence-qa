import unittest

from src.chunker import chunk_pages


class ChunkPagesTests(unittest.TestCase):
    def test_splits_text_with_overlap_and_preserves_metadata(self):
        chunks = chunk_pages(
            [{"page_number": 7, "text": "one two three four five"}],
            chunk_size=3,
            overlap=1,
        )

        self.assertEqual(
            chunks,
            [
                {
                    "page_number": 7,
                    "chunk_index": 1,
                    "text": "one two three",
                },
                {
                    "page_number": 7,
                    "chunk_index": 2,
                    "text": "three four five",
                },
            ],
        )

    def test_skips_empty_pages_and_restarts_chunk_index_per_page(self):
        chunks = chunk_pages(
            [
                {"page_number": 1, "text": ""},
                {"page_number": 2, "text": "alpha beta"},
                {"page_number": 3, "text": "gamma"},
            ],
            chunk_size=2,
            overlap=0,
        )

        self.assertEqual(
            [(chunk["page_number"], chunk["chunk_index"]) for chunk in chunks],
            [(2, 1), (3, 1)],
        )

    def test_rejects_non_positive_chunk_size(self):
        for chunk_size in (0, -1):
            with self.subTest(chunk_size=chunk_size):
                with self.assertRaisesRegex(ValueError, "greater than 0"):
                    chunk_pages([], chunk_size=chunk_size, overlap=0)

    def test_rejects_invalid_overlap(self):
        for overlap in (-1, 3, 4):
            with self.subTest(overlap=overlap):
                with self.assertRaises(ValueError):
                    chunk_pages([], chunk_size=3, overlap=overlap)


if __name__ == "__main__":
    unittest.main()
