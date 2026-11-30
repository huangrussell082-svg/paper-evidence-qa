import unittest

from src.tfidf_retriever import TfidfRetriever


class TfidfRetrieverTests(unittest.TestCase):
    def test_returns_ranked_chunk_copies(self):
        chunks = [
            {
                "page_number": 1,
                "chunk_index": 1,
                "text": "apples and fruit salad",
            },
            {
                "page_number": 2,
                "chunk_index": 1,
                "text": "engines and vehicle maintenance",
            },
        ]
        retriever = TfidfRetriever(chunks)

        results = retriever.search("apple fruit", top_k=2)

        self.assertEqual(
            [result["page_number"] for result in results],
            [1, 2],
        )
        self.assertGreater(results[0]["score"], results[1]["score"])
        self.assertNotIn("score", chunks[0])

    def test_rejects_invalid_search_arguments(self):
        retriever = TfidfRetriever(
            [
                {
                    "page_number": 1,
                    "chunk_index": 1,
                    "text": "cats chase mice",
                }
            ]
        )

        with self.assertRaisesRegex(ValueError, "empty"):
            retriever.search("   ")

        with self.assertRaisesRegex(ValueError, "at least 1"):
            retriever.search("cats", top_k=0)

    def test_excludes_reference_section_by_default(self):
        chunks = [
            {
                "page_number": 1,
                "chunk_index": 1,
                "text": "cats chase mice",
            },
            {
                "page_number": 30,
                "chunk_index": 1,
                "text": "30 References paper citations",
            },
        ]
        retriever = TfidfRetriever(chunks)

        self.assertEqual(len(retriever.chunks), 1)
        self.assertEqual(
            retriever.search("cats")[0]["page_number"],
            1,
        )


if __name__ == "__main__":
    unittest.main()