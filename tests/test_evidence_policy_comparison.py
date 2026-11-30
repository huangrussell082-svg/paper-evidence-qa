import unittest
from collections import Counter

from compare_evidence_policies import MODES, mode_order, model_input


class PolicyComparisonTests(unittest.TestCase):
    def test_each_policy_has_equal_request_positions_across_three_papers(self):
        for repeat in range(2):
            positions = [Counter(), Counter(), Counter()]
            for index in range(24):
                order = mode_order(index, repeat)
                self.assertEqual(set(order), set(MODES))
                for position, mode in enumerate(order):
                    positions[position][mode] += 1
            for counts in positions:
                self.assertEqual(set(counts.values()), {8})

    def test_only_question_and_supplied_passages_are_used_to_build_model_input(self):
        item = model_input("Explain the method?", [
            {"page_number": 2, "chunk_index": 1, "text": "Supplied evidence."}
        ], "query_ranked")
        self.assertIn("Explain the method?", item["prompt"])
        self.assertIn("Supplied evidence.", item["prompt"])
        for field in ["expected_answer", "supporting_pages", "should_refuse"]:
            self.assertNotIn(field, item["prompt"])
