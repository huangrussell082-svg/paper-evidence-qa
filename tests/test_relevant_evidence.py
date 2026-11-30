import copy
import unittest
from types import SimpleNamespace

from src.evidence_selector import expand_relevant_same_page


class RelevantSamePageTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"page_number": p, "chunk_index": i, "text": text}
            for p, i, text in [
                (1, 1, "irrelevant earlier introduction"),
                (1, 2, "selected first result"),
                (2, 1, "selected second result"),
                (2, 2, "critical method detail"),
                (3, 1, "selected third result"),
                (3, 2, "another relevant detail"),
                (9, 1, "unselected page evidence"),
            ]
        ]
        self.base = [self.chunks[1], self.chunks[2], self.chunks[4]]

    def test_question_relevance_can_select_later_hit_pages_without_changing_top3(self):
        calls = []
        def rank(query, candidates):
            calls.append((query, copy.deepcopy(candidates)))
            return [candidates[1], candidates[2], candidates[0]]
        ranker = SimpleNamespace(rerank=rank)
        before = copy.deepcopy(self.base)
        result = expand_relevant_same_page("Explain the method", self.base, self.chunks,
                                          ranker, max_extra_words=6)
        self.assertEqual(result[:3], before)
        self.assertEqual(result[3:], [self.chunks[3], self.chunks[5]])
        self.assertEqual(self.base, before)
        self.assertEqual(calls[0][0], "Explain the method")
        self.assertNotIn(self.chunks[6], calls[0][1])

    def test_preserves_whole_chunks_and_enforces_both_word_caps(self):
        ranker = SimpleNamespace(rerank=lambda query, candidates: candidates)
        result = expand_relevant_same_page("question", self.base, self.chunks,
                                          ranker, max_extra_words=2)
        self.assertEqual(result, self.base)
        result = expand_relevant_same_page("question", self.base, self.chunks,
                                          ranker, max_context_words=12)
        self.assertEqual(result[:3], self.base)
        self.assertLessEqual(sum(len(c["text"].split()) for c in result), 12)

    def test_invalid_base_is_rejected_before_any_scoring(self):
        def forbidden(*args):
            self.fail("Reranker must not be called for invalid base")
        changed = [dict(self.base[0], text="forged"), *self.base[1:]]
        with self.assertRaisesRegex(ValueError, "does not match PDF"):
            expand_relevant_same_page("question", changed, self.chunks,
                                      SimpleNamespace(rerank=forbidden))

    def test_does_not_score_when_no_budget_or_no_supplements(self):
        def forbidden(*args):
            self.fail("Unnecessary scoring")
        ranker = SimpleNamespace(rerank=forbidden)
        self.assertEqual(expand_relevant_same_page("question", self.base, self.chunks,
                         ranker, max_extra_words=0), self.base)
        self.assertEqual(expand_relevant_same_page("question", self.base, self.base,
                         ranker), self.base)

    def test_rejects_reranker_that_drops_injects_or_changes_sources(self):
        changes = [
            lambda cs: cs[:-1],
            lambda cs: [cs[0], cs[0], cs[2]],
            lambda cs: [dict(cs[0], text="forged"), *cs[1:]],
            lambda cs: [dict(cs[0], page_number=99), *cs[1:]],
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                expand_relevant_same_page("question", self.base, self.chunks,
                    SimpleNamespace(rerank=lambda query, candidates: change(candidates)))

    def test_rejects_blank_query_and_negative_budget(self):
        ranker = SimpleNamespace(rerank=lambda query, candidates: candidates)
        with self.assertRaises(ValueError):
            expand_relevant_same_page(" ", self.base, self.chunks, ranker)
        with self.assertRaises(ValueError):
            expand_relevant_same_page("query", self.base, self.chunks, ranker, max_extra_words=-1)
