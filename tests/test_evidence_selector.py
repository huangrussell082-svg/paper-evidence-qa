import unittest

from src.evidence_selector import select_diverse_evidence


class EvidenceSelectorTests(unittest.TestCase):
    @staticmethod
    def result(page: int, rrf_score: float, label: str) -> dict:
        return {
            "page_number": page,
            "rrf_score": rrf_score,
            "text": label,
        }

    def test_preserves_reranker_first_and_fills_by_rrf(self):
        results = [
            self.result(36, 0.20, "reranker first"),
            self.result(20, 0.30, "reranker second"),
            self.result(10, 0.60, "rrf first"),
            self.result(19, 0.50, "rrf second"),
        ]

        selected = select_diverse_evidence(results, top_k=3)

        self.assertEqual(
            [result["page_number"] for result in selected],
            [36, 10, 19],
        )

    def test_prefers_distinct_pages(self):
        results = [
            self.result(11, 0.20, "reranker first"),
            self.result(11, 0.90, "same page"),
            self.result(34, 0.80, "different page"),
            self.result(35, 0.70, "another page"),
        ]

        selected = select_diverse_evidence(results, top_k=3)

        self.assertEqual(
            [result["page_number"] for result in selected],
            [11, 34, 35],
        )

    def test_falls_back_to_same_page_candidates(self):
        results = [
            self.result(2, 0.20, "reranker first"),
            self.result(2, 0.90, "same page high RRF"),
            self.result(3, 0.80, "different page"),
            self.result(2, 0.70, "same page fallback"),
        ]

        selected = select_diverse_evidence(results, top_k=4)

        self.assertEqual(
            [result["text"] for result in selected],
            [
                "reranker first",
                "different page",
                "same page high RRF",
                "same page fallback",
            ],
        )

    def test_returns_copies_without_modifying_candidates(self):
        results = [
            self.result(2, 0.20, "first"),
            self.result(3, 0.90, "second"),
        ]

        selected = select_diverse_evidence(results, top_k=2)
        selected[0]["text"] = "changed"

        self.assertEqual(results[0]["text"], "first")

    def test_rejects_invalid_arguments_and_candidates(self):
        invalid_calls = [
            lambda: select_diverse_evidence([], top_k=0),
            lambda: select_diverse_evidence(
                [{"page_number": 0, "rrf_score": 0.5}],
            ),
            lambda: select_diverse_evidence(
                [{"page_number": 1, "rrf_score": "high"}],
            ),
        ]

        for invalid_call in invalid_calls:
            with self.subTest(call=invalid_call):
                with self.assertRaises(ValueError):
                    invalid_call()


if __name__ == "__main__":
    unittest.main()
