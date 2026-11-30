import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from compare_structured_table_evidence import ParsedTable
from compare_validated_table_calculation import (
    Decision, audit, decide, exact_number, find_table, reference_column_matches,
    reference_rows_match, resolve_column, resolve_rows, tokens,
)
from src.prompt_builder import INSUFFICIENT_EVIDENCE_MESSAGE


class ValidatedTableCalculationTests(unittest.TestCase):
    def setUp(self):
        self.selfrag = ParsedTable(
            2, "Table 2: Results", "after_caption",
            ["PopQA.acc", "TQA.acc", "ASQA.pre", "ASQA.rec"],
            [("Our SELF-RAG 7B", ["54.9", "66.4", "66.9", "67.8"]),
             ("Our SELF-RAG 13B", ["55.8", "69.3", "70.3", "71.3"])],
        )
        self.ablation = ParsedTable(
            3, "Table 3: Ablation", "before_caption", ["LLaMA2-hf-7b", "Other"],
            [("CRAG", ["54.9", "59.8"]), ("w/o. selection", ["50.9", "58.6"]),
             ("Self-CRAG", ["49.0", "61.8"]), ("w/o. selection", ["24.9", "57.9"])],
        )

    def test_exact_decimal_and_hierarchical_metric(self):
        question = "In Table 2, how much higher is Our Self-RAG 13B's ASQA citation precision than Our Self-RAG 7B's?"
        decision = decide(question, self.selfrag, 8)
        self.assertEqual(decision.column, "ASQA.pre")
        self.assertEqual(decision.values, ("70.3", "66.9"))
        self.assertEqual(decision.difference, "3.4")
        self.assertIn("[Page 8]", decision.answer)

    def test_find_table_passes_pdf_page_for_layout_fallback(self):
        page = Mock()
        page.extract_text.side_effect = lambda **kwargs: (
            "Table  1: Results.\nPubMed       Torch Hub\nAlpha       10.0       20.0\nBeta       11.0       21.0"
            if kwargs.get("extraction_mode") == "layout" else
            "Table 1: Results.\nPubMed Torch Hub\nAlpha 10.0 20.0\nBeta 11.0 21.0"
        )
        reader = Mock()
        reader.pages = [page]
        table, page_number, reason = find_table(
            "In Table 1, compare Alpha and Beta on Torch Hub accuracy.",
            [{"page_number": 1}], reader,
        )
        self.assertEqual(reason, "matched")
        self.assertEqual(page_number, 1)
        self.assertEqual(table.columns, ["PubMed", "Torch Hub"])

    def test_pdf_split_model_size_normalizes_without_prefix_guessing(self):
        self.assertEqual(tokens("Our SELF -RAG 13 B"), tokens("Our Self-RAG 13B"))
        table = ParsedTable(2, "Table 2", "after_caption", self.selfrag.columns,
                            [("Our SELF -RAG 7B", self.selfrag.rows[0][1]),
                             ("Our SELF -RAG 13 B", self.selfrag.rows[1][1])])
        question = "How much higher is Our Self-RAG 13B's ASQA citation precision than Our Self-RAG 7B's?"
        self.assertEqual(decide(question, table, 8).difference, "3.4")

    def test_rejects_missing_group_metric_even_if_same_group_has_it(self):
        question = "According to Table 2, what is Our Self-RAG 13B's citation recall on TQA?"
        decision = decide(question, self.selfrag, 8)
        self.assertEqual(decision.reason, "missing_group_metric_field")
        self.assertEqual(decision.answer, INSUFFICIENT_EVIDENCE_MESSAGE)

    def test_uses_correct_ablation_parent(self):
        question = "In Table 3, how much did Self-CRAG's PopQA accuracy with LLaMA2-hf-7b decrease when knowledge selection was removed?"
        decision = decide(question, self.ablation, 8)
        self.assertEqual(decision.values, ("49.0", "24.9"))
        self.assertEqual(decision.difference, "24.1")
        self.assertEqual(decision.rows[1], "Self-CRAG > w/o. selection")

    def test_rejects_missing_confidence_interval(self):
        table = ParsedTable(6, "Table 6", "before_caption", ["executing time(s)"],
                            [("CRAG", ["0.512"]), ("RAG", ["0.363"])])
        decision = decide("What 95% confidence interval does Table 6 report for CRAG's execution time per instance?", table, 10)
        self.assertEqual(decision.reason, "missing_confidence_interval")

    def test_exact_numeric_rejects_ranges_missing_and_percent(self):
        self.assertIsNone(exact_number("26.5~132.4"))
        self.assertIsNone(exact_number("–"))
        self.assertIsNone(exact_number("49.0%"))
        self.assertEqual(str(exact_number("26,168")), "26168")

    def test_ambiguous_row_or_column_refuses(self):
        question = "How much higher is Our Self-RAG 13B on ASQA citation precision?"
        self.assertIsNone(resolve_rows(question, self.selfrag)[0])
        self.assertIsNone(resolve_column("How much higher?", self.selfrag)[0])

    def test_rejects_direction_conflict(self):
        question = "How much higher is Our Self-RAG 7B's PopQA accuracy than Our Self-RAG 13B's?"
        decision = decide(question, self.selfrag, 8)
        self.assertEqual(decision.reason, "direction_conflicts_with_question")

    def test_lower_and_unspecified_difference_use_nonnegative_magnitude(self):
        lower = "How much lower is Our Self-RAG 7B's PopQA accuracy than Our Self-RAG 13B's?"
        decision = decide(lower, self.selfrag, 8)
        self.assertEqual((decision.difference, decision.unit), ("0.9", "percentage points"))
        generic = "What is the difference in PopQA accuracy between Our Self-RAG 7B and Our Self-RAG 13B?"
        self.assertEqual(decide(generic, self.selfrag, 8).difference, "0.9")

    def test_single_value_question_does_not_get_an_unrequested_difference(self):
        question = "In Table 3, what is Self-CRAG's PopQA accuracy with LLaMA2-hf-7b when knowledge selection was removed?"
        decision = decide(question, self.ablation, 8)
        self.assertEqual(decision.reason, "not_a_supported_comparison")
        self.assertEqual(decision.answer, INSUFFICIENT_EVIDENCE_MESSAGE)

    def test_time_and_count_units_are_not_percentage_points(self):
        timing = ParsedTable(6, "Table 6", "before_caption",
                             ["TFLOPs per token", "executing time(s)"],
                             [("RAG", ["26.5", "0.363"]),
                              ("CRAG", ["27.2", "0.512"])])
        decision = decide("According to Table 6, how much longer is CRAG's reported execution time per instance than RAG's?", timing, 10)
        self.assertEqual((decision.difference, decision.unit), ("0.149", "seconds"))
        counts = ParsedTable(3, "Table 3", "after_caption", ["the number of instances"],
                             [("GPT-4 Alpaca Instruction-following", ["26,168"]),
                              ("FLAN-V2 Instruction-following", ["17,817"])])
        decision = decide("According to Table 3, how many more training instances does the GPT-4 Alpaca dataset have than FLAN-V2?", counts, 18)
        self.assertEqual((decision.difference, decision.unit), ("8351", "instances"))

    def test_duplicate_row_prefix_refuses_instead_of_guessing(self):
        table = ParsedTable(3, "Table 3", "after_caption", ["the number of instances"],
                            [("GPT-4 Alpaca A", ["10"]),
                             ("GPT-4 Alpaca B", ["20"]),
                             ("FLAN-V2 C", ["5"])])
        decision = decide("How many more instances does GPT-4 Alpaca have than FLAN-V2?", table, 18)
        self.assertEqual(decision.reason, "rows_not_unique_pair")

    def test_shared_prefix_does_not_invent_unmentioned_model_size(self):
        question = "How much higher is Our Self-RAG 15B's PopQA accuracy than Our Self-RAG 7B's?"
        decision = decide(question, self.selfrag, 8)
        self.assertEqual(decision.reason, "rows_not_unique_pair")

    def test_single_accuracy_column_matches_explicit_question_only(self):
        table = ParsedTable(4, "Table 4", "before_caption", ["Accuracy"],
                            [("Our Retrieval Evaluator (T5-based)", ["84.3"]),
                             ("ChatGPT", ["58.0"])])
        question = "In Table 4, how much higher is Our Retrieval Evaluator (T5-based)'s accuracy than ChatGPT's?"
        decision = decide(question, table, 9)
        self.assertEqual((decision.values, decision.difference, decision.unit),
                         (("84.3", "58.0"), "26.3", "percentage points"))
        self.assertIsNone(resolve_column("How many instances?", table)[0])

    def test_only_action_rows_use_nearest_explicit_parent(self):
        table = ParsedTable(11, "Table 11", "after_caption", ["LLaMA2-hf-7b"],
                            [("CRAG", ["54.9"]), ("only Correct", ["52.4"]),
                             ("Self-CRAG", ["49.0"]), ("only Correct", ["48.6"])])
        question = "In Table 11, how much higher is CRAG's only Correct PopQA accuracy than Self-CRAG's only Correct with LLaMA2-hf-7b?"
        decision = decide(question, table, 16)
        self.assertEqual(decision.rows, ("CRAG > only Correct", "Self-CRAG > only Correct"))
        self.assertEqual(decision.difference, "3.8")
        missing_parent = decide("How much higher is only Correct than only Incorrect with LLaMA2-hf-7b?", table, 16)
        self.assertEqual(missing_parent.reason, "rows_not_unique_pair")

    def test_fact_score_and_unique_acronym_row(self):
        bio = ParsedTable(2, "Table 2", "after_caption", ["Bio.FS", "ASQA.rec"],
                          [("Our SELF-RAG 7B", ["81.2", "67.8"]),
                           ("Our SELF-RAG 13B", ["80.2", "71.3"])])
        question = "In Table 2, how much higher is Our Self-RAG 7B's Bio fact score than Our Self-RAG 13B's?"
        decision = decide(question, bio, 8)
        self.assertEqual((decision.column, decision.difference, decision.unit),
                         ("Bio.FS", "1.0", "points"))
        counts = ParsedTable(3, "Table 3", "after_caption", ["the number of instances"],
                             [("Open Assistant 1 Instruction-following Open-Instruct", ["9,464"]),
                              ("ASQA Knowledge-intensive ASQA", ["3,897"])])
        question = "According to Table 3, how many more training instances does Open Assistant 1 have than ASQA?"
        self.assertEqual(decide(question, counts, 18).difference, "5567")

    def test_audit_requires_row_and_column_identity_not_just_equal_numbers(self):
        case = SimpleNamespace(should_refuse=False)
        reference = {"physical_page": 8, "rows": ["Our Self-RAG 13B", "Our Self-RAG 7B"],
                     "column": "ASQA citation precision (pre)", "values": [70.3, 66.9],
                     "expected_difference": 3.4, "difference_unit": "percentage points"}
        correct = Decision("calculated", "test", 8, "ASQA.pre",
                           ("Our SELF -RAG 13 B", "Our SELF-RAG 7B"),
                           ("70.3", "66.9"), "3.4", "percentage points", "answer")
        self.assertTrue(audit(correct, case, reference)["pass"])
        wrong_row = Decision(**{**correct.__dict__, "rows": ("Other 13B", "Our SELF-RAG 7B")})
        wrong_column = Decision(**{**correct.__dict__, "column": "ASQA.rec"})
        self.assertFalse(audit(wrong_row, case, reference)["pass"])
        self.assertFalse(audit(wrong_column, case, reference)["pass"])
        self.assertTrue(reference_column_matches("executing time(s)", "average execution time per instance (seconds)"))
        self.assertTrue(reference_column_matches("the number of instances", "# of instances"))
        self.assertTrue(reference_rows_match(("Self-CRAG", "Self-CRAG > w/o. selection"),
                                            ["Self-CRAG", "w/o. selection"]))


if __name__ == "__main__":
    unittest.main()
