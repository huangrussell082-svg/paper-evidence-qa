import copy
import unittest
from types import SimpleNamespace
from src.evidence_selector import expand_continuation_evidence


def chunk(page, index, text):
    return {"page_number": page, "chunk_index": index, "text": text}


class ContinuationEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [chunk(1, 1, "the unfinished explanation"),
                       chunk(2, 1, "a figure interrupts it"),
                       chunk(2, 2, "the critical continuation follows"),
                       chunk(3, 1, "complete second source."),
                       chunk(5, 1, "complete third source."),
                       chunk(6, 1, "ranked extra detail"),
                       chunk(7, 1, "outside original page radius")]
        self.base = [self.chunks[i] for i in (0, 3, 4)]
        self.ranker = SimpleNamespace(rerank=lambda q, cs: list(reversed(cs)))

    def test_can_cross_one_page_and_restore_text_after_an_intervening_figure(self):
        before = copy.deepcopy(self.chunks)
        result = expand_continuation_evidence("q", self.base, self.chunks, self.ranker)
        self.assertEqual(result[:3], self.base)
        self.assertEqual(result[3:5], self.chunks[1:3])
        self.assertEqual(self.chunks, before)
        self.assertNotIn(self.chunks[-1], result)

    def test_already_selected_chunk_consumes_a_step_without_duplication(self):
        base = [self.chunks[0], self.chunks[1], self.chunks[4]]
        result = expand_continuation_evidence("q", base, self.chunks, self.ranker,
                                              max_extra_words=4)
        self.assertEqual(result[3:], [self.chunks[2]])
        self.assertEqual(len({(c['page_number'],c['chunk_index']) for c in result}),len(result))

    def test_finished_sentence_defers_to_next_unfinished_anchor(self):
        cs = [chunk(1,1,'A finished sentence.")'),chunk(2,1,'another unfinished source'),
              chunk(2,2,'following text'),chunk(3,1,'last source.')]
        base = [cs[0],cs[1],cs[3]]
        result = expand_continuation_evidence('q',base,cs,self.ranker)
        self.assertEqual(result[3],cs[2])

    def test_missing_physical_page_is_not_bridged_for_continuation(self):
        cs = [chunk(1,1,'unfinished'),chunk(3,1,'distant text'),
              chunk(5,1,'second.'),chunk(8,1,'third.')]
        base = [cs[0],cs[2],cs[3]]
        result = expand_continuation_evidence('q',base,cs,self.ranker)
        self.assertEqual(result,base)

    def test_word_limits_never_truncate_sources(self):
        result = expand_continuation_evidence('q',self.base,self.chunks,self.ranker,
                   max_extra_words=2,max_context_words=10)
        self.assertEqual(result,self.base)

    def test_zero_budget_avoids_reranker_and_invalid_base_is_rejected(self):
        def forbidden(*args):self.fail('Unexpected scoring')
        r=SimpleNamespace(rerank=forbidden)
        self.assertEqual(expand_continuation_evidence('q',self.base,self.chunks,r,
                         max_extra_words=0),self.base)
        with self.assertRaises(ValueError):
            expand_continuation_evidence('q',[dict(self.base[0],text='forged'),*self.base[1:]],
                                         self.chunks,r)
