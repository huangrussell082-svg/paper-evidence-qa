import unittest

from src.context_builder import build_context


class ContextBuilderTests(unittest.TestCase):
    def test_formats_sources_and_cleans_whitespace(self):
        results = [
            {
                "page_number": 19,
                "chunk_index": 1,
                "text": "Majority voting\n  resolved   disagreements.",
                "rerank_score": 2.5,
            },
            {
                "page_number": 20,
                "chunk_index": 2,
                "text": "Samples without a majority were removed.",
                "rerank_score": 1.8,
            },
        ]

        context = build_context(results)

        self.assertEqual(
            context,
            '<passage physical_page="19">\n'
            "Majority voting resolved disagreements.\n"
            "</passage>\n\n"
            '<passage physical_page="20">\n'
            "Samples without a majority were removed.\n"
            "</passage>",
        )

        self.assertNotIn("Source", context)
        self.assertNotIn("Chunk", context)
        self.assertNotIn("[Page", context)

    def test_does_not_modify_original_results(self):
        results = [
            {
                "page_number": 1,
                "chunk_index": 1,
                "text": "Text\nwith spacing.",
            }
        ]

        build_context(results)

        self.assertEqual(
            results[0]["text"],
            "Text\nwith spacing.",
        )

    def test_rejects_empty_results(self):
        with self.assertRaisesRegex(ValueError, "no results"):
            build_context([])

    def test_rejects_missing_fields(self):
        results = [
            {
                "page_number": 1,
                "text": "Missing chunk index.",
            }
        ]

        with self.assertRaisesRegex(ValueError, "chunk_index"):
            build_context(results)

    def test_rejects_unusable_text(self):
        results = [
            {
                "page_number": 1,
                "chunk_index": 1,
                "text": "   ",
            }
        ]

        with self.assertRaisesRegex(ValueError, "usable text"):
            build_context(results)


if __name__ == "__main__":
    unittest.main()
