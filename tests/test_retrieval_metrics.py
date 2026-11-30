import unittest

from src.evaluation_cases import EvidenceGroup
from src.retrieval_metrics import (
    evaluate_claim_coverage,
    evaluate_passage_coverage,
    evaluate_ranking,
    summarize_claim_coverage,
    summarize_metrics,
)


class RetrievalMetricsTests(unittest.TestCase):
    @staticmethod
    def results(*pages: int) -> list[dict]:
        return [{"page_number": page} for page in pages]

    def test_scores_first_rank_hit(self):
        record = evaluate_ranking(
            self.results(2, 8, 10),
            supporting_pages=[2, 20],
        )

        self.assertEqual(record["hit_at"], {1: True, 3: True})
        self.assertEqual(record["first_relevant_rank"], 1)
        self.assertEqual(record["reciprocal_rank"], 1.0)

    def test_uses_first_match_among_multiple_supporting_pages(self):
        record = evaluate_ranking(
            self.results(8, 20, 19),
            supporting_pages=[19, 20],
        )

        self.assertEqual(record["hit_at"], {1: False, 3: True})
        self.assertEqual(record["first_relevant_rank"], 2)
        self.assertEqual(record["reciprocal_rank"], 0.5)

    def test_scores_miss_as_zero(self):
        record = evaluate_ranking(
            self.results(1, 3, 5),
            supporting_pages=[2],
        )

        self.assertEqual(record["hit_at"], {1: False, 3: False})
        self.assertIsNone(record["first_relevant_rank"])
        self.assertEqual(record["reciprocal_rank"], 0.0)

    def test_summarizes_query_metrics(self):
        records = [
            evaluate_ranking(self.results(2, 8, 10), [2]),
            evaluate_ranking(self.results(8, 20, 19), [19, 20]),
            evaluate_ranking(self.results(1, 3, 5), [2]),
        ]

        summary = summarize_metrics(records)

        self.assertEqual(summary["evaluated_queries"], 3)
        self.assertAlmostEqual(summary["hit_at_1"], 1 / 3)
        self.assertAlmostEqual(summary["hit_at_3"], 2 / 3)
        self.assertAlmostEqual(summary["mrr_at_10"], 0.5)

    def test_rejects_invalid_metric_inputs(self):
        invalid_calls = [
            lambda: evaluate_ranking([], []),
            lambda: evaluate_ranking([], [1], hit_ks=[]),
            lambda: evaluate_ranking([], [1], hit_ks=[3], mrr_depth=2),
            lambda: evaluate_ranking([{"page_number": 0}], [1]),
        ]

        for invalid_call in invalid_calls:
            with self.subTest(call=invalid_call):
                with self.assertRaises(ValueError):
                    invalid_call()

    def test_scores_atomic_claim_coverage(self):
        groups = [
            EvidenceGroup("Majority voting was used.", [19]),
            EvidenceGroup("Ambiguous samples were removed.", [20, 36]),
        ]

        record = evaluate_claim_coverage(
            self.results(36, 10, 18),
            groups,
        )

        self.assertEqual(record["covered_claims"], 1)
        self.assertEqual(record["total_claims"], 2)
        self.assertEqual(record["claim_recall"], 0.5)
        self.assertFalse(record["full_evidence_coverage"])
        self.assertEqual(record["claim_matches"][1]["matched_pages"], [36])

    def test_summarizes_claim_coverage_with_micro_recall(self):
        records = [
            evaluate_claim_coverage(
                self.results(36, 10, 18),
                [
                    EvidenceGroup("Claim A", [19]),
                    EvidenceGroup("Claim B", [36]),
                ],
            ),
            evaluate_claim_coverage(
                self.results(2, 8, 10),
                [EvidenceGroup("Claim C", [2])],
            ),
        ]

        summary = summarize_claim_coverage(records)

        self.assertEqual(summary["claim_evaluated_queries"], 2)
        self.assertEqual(summary["evaluated_claims"], 3)
        self.assertAlmostEqual(summary["claim_recall_at_3"], 2 / 3)
        self.assertEqual(summary["full_evidence_coverage_at_3"], 0.5)

    def test_rejects_invalid_claim_coverage_inputs(self):
        invalid_calls = [
            lambda: evaluate_claim_coverage([], []),
            lambda: evaluate_claim_coverage(
                [],
                [EvidenceGroup("Claim", [1])],
                k=0,
            ),
            lambda: summarize_claim_coverage([]),
        ]

        for invalid_call in invalid_calls:
            with self.subTest(call=invalid_call):
                with self.assertRaises(ValueError):
                    invalid_call()

    def test_passage_coverage_detects_same_page_wrong_chunk(self):
        groups = [EvidenceGroup("T5-large initializes evaluator", [4], [["T5-large"]])]
        results = [{"page_number": 4, "chunk_index": 2, "text": "ChatGPT comparison. 0.77B."}]

        record = evaluate_passage_coverage(results, groups)

        self.assertEqual(record["page_covered_claims"], 1)
        self.assertEqual(record["passage_covered_claims"], 0)
        self.assertFalse(record["full_passage_coverage"])

    def test_passage_signature_requires_same_source_and_supporting_page(self):
        groups = [EvidenceGroup("Two-part fact", [4], [["first part", "second part"]])]
        results = [
            {"page_number": 4, "chunk_index": 1, "text": "FIRST  part only"},
            {"page_number": 4, "chunk_index": 2, "text": "second part only"},
            {"page_number": 5, "chunk_index": 1, "text": "first part and second part"},
        ]

        self.assertEqual(
            evaluate_passage_coverage(results, groups)["passage_covered_claims"],
            0,
        )

    def test_passage_coverage_accepts_alternative_signature(self):
        groups = [EvidenceGroup("Fact", [4], [["missing"], ["target", "evidence"]])]
        results = [{"page_number": 4, "chunk_index": 3, "text": " TARGET  evidence "}]

        record = evaluate_passage_coverage(results, groups)

        self.assertEqual(record["passage_covered_claims"], 1)
        self.assertEqual(record["claim_matches"][0]["matched_sources"][0], {
            "page_number": 4, "chunk_index": 3, "signature_index": 1,
        })

    def test_passage_coverage_requires_annotations_and_text(self):
        with self.assertRaisesRegex(ValueError, "passage_signatures"):
            evaluate_passage_coverage([], [EvidenceGroup("Fact", [4])])
        with self.assertRaisesRegex(ValueError, "non-empty text"):
            evaluate_passage_coverage(
                [{"page_number": 4, "text": ""}],
                [EvidenceGroup("Fact", [4], [["target"]])],
            )


if __name__ == "__main__":
    unittest.main()
