import unittest
from unittest.mock import Mock

from compare_structured_table_evidence import (
    infer_columns,
    parse_numbered_table,
    render_structured_table,
    structured_sources,
    variant_order,
)


class StructuredTableEvidenceTests(unittest.TestCase):
    def test_balances_request_order(self):
        self.assertEqual(variant_order(0, 0), ("top3", "structured_table"))
        self.assertEqual(variant_order(0, 1), ("structured_table", "top3"))

    def test_caption_after_table_keeps_parent_for_repeated_ablation_rows(self):
        text = """Model-A Model-B
Base 40.0 60.0
w/o. selection 35.0 55.0
Other-Base 50.0 70.0
w/o. selection 25.0 65.0
Table 3: Ablation results.
"""
        table = parse_numbered_table(text, 3)
        self.assertIsNotNone(table)
        self.assertEqual(table.caption_side, "before_caption")
        self.assertEqual(table.columns, ["Model-A", "Model-B"])
        rendered = render_structured_table(table)
        self.assertIn("Base > w/o. selection: Model-A=35.0", rendered)
        self.assertIn("Other-Base > w/o. selection: Model-A=25.0", rendered)

    def test_caption_before_table_builds_hierarchical_column_keys(self):
        text = """Table 2: Results.
Task groups
TaskA TaskB TaskC
LM (acc) (acc) (pre) (rec)
Group label
Our Model 7B 10.0 20.0 30.0 40.0
Our Model 13B 11.0 22.0 33.0 44.0
5 Results
Further analysis.
"""
        table = parse_numbered_table(text, 2)
        self.assertIsNotNone(table)
        self.assertEqual(table.caption_side, "after_caption")
        self.assertEqual(table.columns, ["TaskA.acc", "TaskB.acc", "TaskC.pre", "TaskC.rec"])
        rendered = render_structured_table(table)
        self.assertIn("Our Model 13B: TaskA.acc=11.0", rendered)
        self.assertIn("TaskC.rec=44.0", rendered)
        self.assertNotIn("TaskB.rec=", rendered)

    def test_task_label_below_column_names_does_not_hide_columns(self):
        text = """Model-A Model-B
PopQA
CRAG 54.9 59.8
RAG 50.5 52.8
Table 5: Comparison results.
"""
        table = parse_numbered_table(text, 5)
        self.assertIsNotNone(table)
        self.assertEqual(table.columns, ["Model-A", "Model-B"])

    def test_repeated_metric_blocks_require_explicit_model_headings(self):
        text = """Table 12: Results.
Model-X (3B) Model-Y (7B)
Types Methods EM F1 Acc EM F1 Acc
Method A 10.0 20.0 30.0 40.0 50.0 60.0
Method B 11.0 21.0 31.0 41.0 51.0 61.0
"""
        table = parse_numbered_table(text, 12)
        self.assertIsNotNone(table)
        self.assertEqual(table.columns, ["Model-X (3B).EM", "Model-X (3B).F1",
                                         "Model-X (3B).Acc", "Model-Y (7B).EM",
                                         "Model-Y (7B).F1", "Model-Y (7B).Acc"])
        self.assertIsNone(infer_columns(["Model-X (3B) Model-Y (7B)",
                                         "Types Methods EM F1 Acc EM F1 Time"], 6))

    def test_classifier_accuracy_band_preserves_named_classes(self):
        text = """Table 13: Classification results.
QA Classifier (Accuracy)
Methods F1 Step All No One Multi
Baseline 40.0 100 50.0 20.0 60.0 70.0
Proposed 45.0 110 55.0 25.0 65.0 75.0
"""
        table = parse_numbered_table(text, 13)
        self.assertIsNotNone(table)
        self.assertEqual(table.columns, ["QA.F1", "QA.Step", "All.acc",
                                         "No.acc", "One.acc", "Multi.acc"])

    def test_parenthesized_two_column_units_do_not_split_into_tokens(self):
        text = """Table 14: Timing and share.
Labels Time/Query (Sec.) Percentage (%)
Short (A) 1.20 25.00
Long (B) 3.40 75.00
"""
        table = parse_numbered_table(text, 14)
        self.assertIsNotNone(table)
        self.assertEqual(table.columns, ["Time/Query (Sec.)", "Percentage (%)"])

    def test_page_layout_recovers_multiword_column_without_guessing_from_plain_text(self):
        plain = """Table 1: Domain results.
PubMed HotPot HuggingFace Torch Hub TensorFlow
Baseline 10.0 20.0 30.0 40.0 50.0
RAFT 11.0 21.0 31.0 41.0 51.0
"""
        layout = """Table  1: Domain results.
PubMed       HotPot       HuggingFace       Torch Hub       TensorFlow
Baseline       10.0       20.0       30.0       40.0       50.0
RAFT           11.0       21.0       31.0       41.0       51.0
"""
        self.assertIsNone(parse_numbered_table(plain, 1))
        page = Mock()
        page.extract_text.side_effect = lambda **kwargs: (
            layout if kwargs.get("extraction_mode") == "layout" else plain
        )
        table = parse_numbered_table(page, 1)
        self.assertIsNotNone(table)
        self.assertEqual(table.columns, ["PubMed", "HotPot", "HuggingFace",
                                         "Torch Hub", "TensorFlow"])
        self.assertEqual(table.rows[1], ("RAFT", ["11.0", "21.0", "31.0", "41.0", "51.0"]))

    def test_page_layout_rejects_interleaved_columns_and_incomplete_rows(self):
        page = Mock()
        page.extract_text.side_effect = lambda **kwargs: (
            "Table  4: Results.\nA       B\nModel       10.0x       20.0\nOther       11.0       21.0"
            if kwargs.get("extraction_mode") == "layout" else
            "Table 4: Results.\nA B\nModel 10.0x 20.0\nOther 11.0 21.0"
        )
        self.assertIsNone(parse_numbered_table(page, 4))

    def test_only_action_rows_keep_their_parent_group(self):
        text = """Table 11: Action ablation.
Model-A Model-B
CRAG 54.9 59.8
only Correct 52.4 56.7
Self-CRAG 49.0 61.8
only Correct 48.6 57.2
"""
        table = parse_numbered_table(text, 11)
        self.assertIsNotNone(table)
        rendered = render_structured_table(table)
        self.assertIn("CRAG > only Correct: Model-A=52.4", rendered)
        self.assertIn("Self-CRAG > only Correct: Model-A=48.6", rendered)

    def test_rejects_wrong_number_and_ambiguous_columns(self):
        text = """A confusing header of several words
Model 10.0 20.0
Table 3: Results.
"""
        self.assertIsNone(parse_numbered_table(text, 30))
        self.assertIsNone(parse_numbered_table(text, 3))
        self.assertIsNone(infer_columns(["One Two Three"], 2))

    def test_single_numeric_looking_prompt_line_is_not_a_table(self):
        text = """A prompt for the evaluator
Answer yes or no 1
Table 8: Direct prompt for the evaluator.
"""
        self.assertIsNone(parse_numbered_table(text, 8))

    def test_uses_only_pages_in_saved_top3_and_falls_back_on_cap(self):
        base = [{"page_number": 2, "chunk_index": 1, "text": "Baseline text"}]
        page = Mock()
        page.extract_text.return_value = "Model-A Model-B\nAlpha 10.0 20.0\nBeta 11.0 21.0\nTable 3: Results."
        reader = Mock()
        reader.pages = [Mock(), page, Mock()]
        sources, info = structured_sources("According to Table 3, what is Alpha?", base, reader)
        self.assertEqual(info["status"], "structured")
        self.assertEqual(sources[0]["page_number"], 2)
        self.assertEqual(len(sources), 1)
        self.assertNotEqual(sources, base)
        reader.pages[0].extract_text.assert_not_called()
        reader.pages[2].extract_text.assert_not_called()
        fallback, info = structured_sources("Table 3", base, reader, max_words=1)
        self.assertEqual(info["status"], "word_cap_exceeded")
        self.assertEqual(fallback, base)

    def test_missing_or_multiple_table_captions_fall_back(self):
        base = [{"page_number": 1, "chunk_index": 1, "text": "Baseline text"}]
        reader = Mock()
        reader.pages = [Mock()]
        reader.pages[0].extract_text.return_value = "Model-A Model-B\nAlpha 10.0 20.0\nTable 2: Results."
        sources, info = structured_sources("Table 3", base, reader)
        self.assertEqual(info["status"], "not_unambiguously_parsed")
        self.assertEqual(sources, base)
        reader.pages[0].extract_text.return_value += "\nTable 2: Repeated caption."
        self.assertIsNone(parse_numbered_table(reader.pages[0].extract_text(), 2))


if __name__ == "__main__":
    unittest.main()
