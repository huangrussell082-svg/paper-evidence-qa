import copy
import unittest
from types import SimpleNamespace

from compare_adjacent_evidence import MODES
from compare_evidence_policies import mode_order
from src.evidence_selector import expand_relevant_adjacent_pages


class AdjacentEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"page_number": p, "chunk_index": i, "text": text}
            for p, i, text in [
                (1, 1, "preceding physical page"), (2, 1, "strongest base evidence"),
                (2, 2, "same page supplement"), (3, 1, "next physical page continuation"),
                (4, 1, "second base evidence"), (6, 1, "third base evidence"),
                (8, 1, "must not bridge missing page seven"),
            ]
        ]
        self.base = [dict(self.chunks[i], rerank_score=10-i) for i in (1, 4, 5)]

    def test_includes_immediate_physical_neighbours_without_bridging_missing_pages(self):
        seen = []
        def rank(query, candidates):
            seen.extend(candidates)
            return list(reversed(candidates))
        result = expand_relevant_adjacent_pages("method", self.base, self.chunks, SimpleNamespace(rerank=rank))
        self.assertEqual({c["page_number"] for c in seen}, {1, 2, 3})
        self.assertEqual(result[:3], self.base)
        self.assertEqual(result[3], self.chunks[3])
        self.assertNotIn(self.chunks[-1], result)

    def test_preserves_base_metadata_and_does_not_mutate_inputs(self):
        before = copy.deepcopy((self.base, self.chunks))
        result = expand_relevant_adjacent_pages("q", self.base, self.chunks,
                 SimpleNamespace(rerank=lambda q, cs: cs), max_extra_words=3)
        self.assertEqual((self.base, self.chunks), before)
        result[0]["text"] = "changed result"
        self.assertEqual((self.base, self.chunks), before)

    def test_whole_chunks_must_fit_both_word_caps(self):
        ranker = SimpleNamespace(rerank=lambda q, cs: list(reversed(cs)))
        result = expand_relevant_adjacent_pages("q", self.base, self.chunks, ranker,
                                               max_extra_words=3, max_context_words=12)
        self.assertEqual(result[3:], [self.chunks[2]])
        self.assertEqual(sum(len(c["text"].split()) for c in result), 12)

    def test_rejects_changed_reference_text_before_scoring(self):
        def forbidden(*args):
            self.fail("Invalid source must not reach scorer")
        changed = [dict(self.base[0], text="tampered"), *self.base[1:]]
        with self.assertRaises(ValueError):
            expand_relevant_adjacent_pages("q", changed, self.chunks, SimpleNamespace(rerank=forbidden))

    def test_rejects_reranker_source_injection(self):
        ranker = SimpleNamespace(rerank=lambda q, cs: [*cs, self.chunks[-1]])
        with self.assertRaises(ValueError):
            expand_relevant_adjacent_pages("q", self.base, self.chunks, ranker)

    def test_zero_budget_avoids_model_call(self):
        def forbidden(*args):
            self.fail("No scoring with zero budget")
        result = expand_relevant_adjacent_pages("q", self.base, self.chunks,
                 SimpleNamespace(rerank=forbidden), max_extra_words=0)
        self.assertEqual(result, self.base)

    def test_adjacent_experiment_balances_modes_and_rejects_invalid_declarations(self):
        from collections import Counter
        for repeat in range(2):
            positions = [Counter(), Counter(), Counter()]
            for i in range(24):
                for position, mode in enumerate(mode_order(i, repeat, MODES)):
                    positions[position][mode] += 1
            for counts in positions:
                self.assertEqual(set(counts.values()), {8})
        with self.assertRaises(ValueError):
            mode_order(0, 0, ("same", "same", "other"))
