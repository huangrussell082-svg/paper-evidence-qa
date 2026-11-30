import unittest

from src.page_continuations import find_page_continuations, supplement_with_continuation


def page(number, lines):
    return {
        "page_number": number, "height": 800,
        "text": "\n".join(text for text, _, _ in lines),
        "runs": lines,
    }


class PageContinuationTests(unittest.TestCase):
    def setUp(self):
        self.first = page(4, [
            ("The critic produces training labels.", 144, 10),
            ("A larger model can be used to", 125, 10),
            ("Footnote unrelated to the sentence.", 85, 8),
        ])
        self.second = page(5, [
            ("Figure 2: Overview of the procedure.", 715, 10),
            ("It shows examples for the reader.", 704, 10),
            ("supply those annotations for distillation.", 676, 10),
            ("The critic is then trained on them.", 665, 10),
        ])

    def test_caption_and_footnote_are_skipped_with_page_provenance(self):
        [bridge] = find_page_continuations([self.first, self.second])
        self.assertEqual([part["page_number"] for part in bridge], [4, 5])
        self.assertTrue(bridge[0]["text"].endswith("used to"))
        self.assertTrue(bridge[1]["text"].startswith("supply those annotations"))
        self.assertNotIn("Footnote", bridge[0]["text"])
        self.assertNotIn("Figure", bridge[1]["text"])

    def test_missing_page_is_not_crossed(self):
        missing = {**self.second, "page_number": 6}
        self.assertEqual(find_page_continuations([self.first, missing]), [])

    def test_ranked_bridge_is_expanded_into_two_source_pages_within_budget(self):
        [bridge] = find_page_continuations([self.first, self.second])
        base = [{"page_number": 4, "chunk_index": i, "text": "word " * 200}
                for i in range(1, 7)]

        class Ranker:
            def rerank(self, question, candidates):
                return list(reversed(candidates))

        selected = supplement_with_continuation("How were labels produced?", base, [bridge], Ranker())
        self.assertEqual(selected[:3], base[:3])
        self.assertEqual([part["page_number"] for part in selected[3:5]], [4, 5])
        self.assertLessEqual(sum(len(s["text"].split()) for s in selected), 1200)
