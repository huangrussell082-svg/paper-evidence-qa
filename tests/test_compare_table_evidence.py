import unittest

from compare_table_evidence import expand_table_caption, load_model_evidence, variant_order, word_count
from src.evaluation_cases import EvaluationCase, EvidenceGroup
from src.retrieval_metrics import evaluate_passage_coverage


class TableEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"page_number": 8, "chunk_index": 1, "text": "introduction and unrelated discussion"},
            {"page_number": 8, "chunk_index": 2, "text": "Table 3: Results for PopQA"},
            {"page_number": 8, "chunk_index": 3, "text": "Self-CRAG 49.0 w/o. selection 24.9"},
            {"page_number": 9, "chunk_index": 1, "text": "another page with Table 3: but no answer"},
            {"page_number": 10, "chunk_index": 1, "text": "unretrieved Table 3: 49.0 24.9"},
        ]

    def test_adds_caption_and_neighbor_only_from_selected_pages(self):
        base = [self.chunks[0]]
        result = expand_table_caption(base, self.chunks, "In Table 3, what changed?")
        self.assertEqual(result[:1], base)
        self.assertEqual(
            [(item["page_number"], item["chunk_index"]) for item in result[1:]],
            [(8, 2), (8, 3)],
        )
        self.assertNotIn(self.chunks[4], result)
        self.assertIsNot(result[0], base[0])

    def test_exact_table_number_and_no_caption_fall_back_to_base(self):
        base = [self.chunks[0]]
        self.assertEqual(expand_table_caption(base, self.chunks, "Explain Table 30"), base)
        self.assertEqual(expand_table_caption(base, self.chunks, "What changed?"), base)

    def test_caps_keep_whole_chunks_and_do_not_drop_base(self):
        base = [self.chunks[0]]
        result = expand_table_caption(
            base, self.chunks, "Table 3", max_extra_words=5, max_context_words=9,
        )
        self.assertEqual(result, [self.chunks[0], self.chunks[1]])
        self.assertLessEqual(word_count(result), 9)
        with self.assertRaisesRegex(ValueError, "exceeds max_context_words"):
            expand_table_caption(base, self.chunks, "Table 3", max_context_words=2)

    def test_rejects_duplicate_or_stale_saved_passages(self):
        with self.assertRaisesRegex(ValueError, "Duplicate base chunk"):
            expand_table_caption([self.chunks[0], self.chunks[0]], self.chunks, "Table 3")
        stale = dict(self.chunks[0], text="different PDF text")
        with self.assertRaisesRegex(ValueError, "does not match PDF"):
            expand_table_caption([stale], self.chunks, "Table 3")

    def test_added_table_row_changes_passage_coverage(self):
        base = [self.chunks[0]]
        group = EvidenceGroup("49.0 to 24.9", [8], [["49.0", "24.9"]])
        expanded = expand_table_caption(base, self.chunks, "In Table 3, what changed?")
        self.assertFalse(evaluate_passage_coverage(base, [group], k=1)["full_passage_coverage"])
        self.assertTrue(evaluate_passage_coverage(expanded, [group], k=len(expanded))["full_passage_coverage"])

    def test_balances_request_order(self):
        self.assertEqual(variant_order(0, 0), ("top3", "table_caption_expanded"))
        self.assertEqual(variant_order(0, 1), ("table_caption_expanded", "top3"))

    def test_selects_matching_model_when_strategy_is_shared(self):
        case = EvaluationCase("T1", "What does Table 3 show?", "An answer", [8])
        sources = [self.chunks[0], self.chunks[1], self.chunks[2]]
        payload = {"models": [
            {"model": "other", "evidence_strategy": "reranker", "results": [
                {"case_id": "T1", "question": case.question, "retrieved_sources": [self.chunks[3]]}
            ]},
            {"model": "qwen3.5:4b", "evidence_strategy": "reranker", "results": [
                {"case_id": "T1", "question": case.question, "retrieved_sources": sources}
            ]},
        ]}
        self.assertEqual(load_model_evidence(payload, [case], "qwen3.5:4b", "reranker"), {"T1": sources})

    def test_rejects_stale_or_ambiguous_model_evidence(self):
        case = EvaluationCase("T1", "What does Table 3 show?", "An answer", [8])
        record = {"case_id": "T1", "question": case.question, "retrieved_sources": self.chunks[:3]}
        run = {"model": "qwen3.5:4b", "evidence_strategy": "reranker", "results": [record]}
        with self.assertRaisesRegex(ValueError, "exactly one matching"):
            load_model_evidence({"models": [run, run]}, [case], "qwen3.5:4b", "reranker")
        with self.assertRaisesRegex(ValueError, "Question mismatch"):
            load_model_evidence({"models": [dict(run, results=[dict(record, question="Changed")])]},
                                [case], "qwen3.5:4b", "reranker")
        with self.assertRaisesRegex(ValueError, "exactly three saved chunks"):
            load_model_evidence({"models": [dict(run, results=[dict(record, retrieved_sources=self.chunks[:2])])]},
                                [case], "qwen3.5:4b", "reranker")


if __name__ == "__main__":
    unittest.main()
