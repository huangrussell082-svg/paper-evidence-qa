import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from compare_prompt_variants import (
    build_concise_prompt,
    load_fixed_evidence,
    variant_order,
)
from src.evaluation_cases import EvaluationCase
from src.prompt_builder import build_answer_prompt


class ComparePromptVariantsTests(unittest.TestCase):
    def test_prompt_variants_share_page_only_context(self):
        sources = [{"page_number": 19, "chunk_index": 2, "text": "A fact."}]
        concise = build_concise_prompt("Question?", sources)
        current = build_answer_prompt("Question?", sources)
        context = '<passage physical_page="19">\nA fact.\n</passage>'

        self.assertIn(context, concise)
        self.assertIn(context, current)
        self.assertNotIn("[Source", concise)
        self.assertNotIn("[Source", current)
        self.assertNotEqual(concise, current)

    def test_order_is_balanced_across_repeats(self):
        self.assertEqual(variant_order(0, 0), ("concise", "current"))
        self.assertEqual(variant_order(0, 1), ("current", "concise"))
        self.assertEqual(variant_order(1, 0), ("current", "concise"))

    def test_rejects_evidence_from_a_different_question(self):
        case = EvaluationCase("Q1", "New question?", "Answer", [19])
        payload = {
            "models": [{
                "evidence_strategy": "diversity",
                "results": [{
                    "case_id": "Q1",
                    "question": "Old question?",
                    "retrieved_sources": [{
                        "page_number": 19,
                        "chunk_index": 1,
                        "text": "A fact.",
                    }],
                }],
            }],
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Question mismatch"):
                load_fixed_evidence(path, [case], "diversity")


if __name__ == "__main__":
    unittest.main()
