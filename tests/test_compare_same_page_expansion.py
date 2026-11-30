import unittest

from compare_same_page_expansion import (
    expand_same_page,
    passage_coverage,
    variant_order,
    word_count,
)
from src.evaluation_cases import EvaluationCase, EvidenceGroup


class SamePageExpansionTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"page_number": 4, "chunk_index": 1, "text": "T5-large initializes evaluator"},
            {"page_number": 4, "chunk_index": 2, "text": "some intermediate words"},
            {"page_number": 4, "chunk_index": 3, "text": "0.77B model parameters"},
            {"page_number": 8, "chunk_index": 1, "text": "unrelated page eight"},
            {"page_number": 9, "chunk_index": 1, "text": "unselected page nine"},
        ]

    def test_preserves_base_and_adds_earlier_same_page_chunks(self):
        base = [self.chunks[2], self.chunks[3]]
        expanded = expand_same_page(base, self.chunks)
        self.assertEqual(expanded[:2], base)
        self.assertEqual([(x["page_number"], x["chunk_index"]) for x in expanded[2:]], [(4, 1), (4, 2)])
        self.assertNotIn(self.chunks[4], expanded)

    def test_applies_both_caps_without_splitting_or_dropping_base(self):
        base = [self.chunks[2]]
        expanded = expand_same_page(base, self.chunks, max_extra_words=3, max_context_words=6)
        self.assertEqual(expanded, [self.chunks[2], self.chunks[0]])
        self.assertLessEqual(word_count(expanded), 6)
        with self.assertRaisesRegex(ValueError, "exceeds max_context_words"):
            expand_same_page(base, self.chunks, max_context_words=2)

    def test_rejects_saved_chunk_that_does_not_match_pdf(self):
        altered = dict(self.chunks[2], text="different PDF text")
        with self.assertRaisesRegex(ValueError, "does not match PDF"):
            expand_same_page([altered], self.chunks)

    def test_rejects_duplicate_saved_chunk(self):
        with self.assertRaisesRegex(ValueError, "duplicate base chunk"):
            expand_same_page([self.chunks[2], self.chunks[2]], self.chunks)

    def test_passage_coverage_changes_when_missing_chunk_is_added(self):
        case = EvaluationCase(
            "C2", "Which model?", "T5-large", [4],
            evidence_groups=[EvidenceGroup("T5 initializer", [4], [["T5-large", "initializes"]])],
        )
        self.assertEqual(passage_coverage(case, [self.chunks[2]])["passage_covered_claims"], 0)
        expanded = expand_same_page([self.chunks[2]], self.chunks)
        self.assertEqual(passage_coverage(case, expanded)["passage_covered_claims"], 1)

    def test_balances_request_order_across_repeats(self):
        self.assertEqual(variant_order(0, 0), ("top3", "same_page_expanded"))
        self.assertEqual(variant_order(0, 1), ("same_page_expanded", "top3"))


if __name__ == "__main__":
    unittest.main()
