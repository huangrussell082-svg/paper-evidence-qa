import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.evaluation_cases import load_evaluation_cases, select_cases


class EvaluationCasesTests(unittest.TestCase):
    def write_cases(self, payload: dict) -> Path:
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        path = Path(temporary_directory.name) / "cases.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_loads_and_filters_valid_cases(self):
        path = self.write_cases(
            {
                "cases": [
                    {
                        "case_id": "Q1",
                        "question": "What method was used?",
                        "expected_answer": "Method A.",
                        "supporting_pages": [2, 3],
                        "evidence_groups": [
                            {
                                "claim": "Method A was used.",
                                "supporting_pages": [2],
                            }
                        ],
                        "should_refuse": False,
                    },
                    {
                        "case_id": "R1",
                        "question": "What is not reported?",
                        "expected_answer": "Insufficient evidence.",
                        "supporting_pages": [],
                        "should_refuse": True,
                    },
                ]
            }
        )

        cases = load_evaluation_cases(path)

        self.assertEqual([case.case_id for case in cases], ["Q1", "R1"])
        self.assertEqual(cases[0].evidence_groups[0].claim, "Method A was used.")
        self.assertEqual(cases[0].evidence_groups[0].supporting_pages, [2])
        self.assertEqual(
            [case.case_id for case in select_cases(cases, False)],
            ["Q1"],
        )
        self.assertEqual(
            [case.case_id for case in select_cases(cases, True)],
            ["Q1", "R1"],
        )

    def test_rejects_duplicate_case_ids(self):
        record = {
            "case_id": "Q1",
            "question": "Question?",
            "expected_answer": "Answer.",
            "supporting_pages": [1],
        }
        path = self.write_cases({"cases": [record, record]})

        with self.assertRaisesRegex(ValueError, "Duplicate evaluation case_id"):
            load_evaluation_cases(path)

    def test_rejects_refusal_case_with_supporting_pages(self):
        path = self.write_cases(
            {
                "cases": [
                    {
                        "case_id": "R1",
                        "question": "Question?",
                        "expected_answer": "Insufficient evidence.",
                        "supporting_pages": [4],
                        "should_refuse": True,
                    }
                ]
            }
        )

        with self.assertRaisesRegex(ValueError, "must not declare"):
            load_evaluation_cases(path)

    def test_rejects_answerable_case_without_supporting_pages(self):
        path = self.write_cases(
            {
                "cases": [
                    {
                        "case_id": "Q1",
                        "question": "Question?",
                        "expected_answer": "Answer.",
                        "supporting_pages": [],
                    }
                ]
            }
        )

        with self.assertRaisesRegex(ValueError, "must declare supporting pages"):
            load_evaluation_cases(path)

    def test_rejects_evidence_group_page_not_declared_by_case(self):
        path = self.write_cases(
            {
                "cases": [
                    {
                        "case_id": "Q1",
                        "question": "Question?",
                        "expected_answer": "Answer.",
                        "supporting_pages": [2],
                        "evidence_groups": [
                            {
                                "claim": "Atomic fact.",
                                "supporting_pages": [3],
                            }
                        ],
                    }
                ]
            }
        )

        with self.assertRaisesRegex(ValueError, "pages not listed"):
            load_evaluation_cases(path)

    def test_loads_optional_passage_signatures(self):
        path = self.write_cases({"cases": [{
            "case_id": "Q1",
            "question": "Question?",
            "expected_answer": "Answer.",
            "supporting_pages": [4],
            "evidence_groups": [{
                "claim": "A fact.",
                "supporting_pages": [4],
                "passage_signatures": [[" first phrase ", "second phrase"], ["alternative"]],
            }],
        }]})

        group = load_evaluation_cases(path)[0].evidence_groups[0]
        self.assertEqual(
            group.passage_signatures,
            [["first phrase", "second phrase"], ["alternative"]],
        )

    def test_rejects_empty_passage_signature(self):
        path = self.write_cases({"cases": [{
            "case_id": "Q1",
            "question": "Question?",
            "expected_answer": "Answer.",
            "supporting_pages": [4],
            "evidence_groups": [{
                "claim": "A fact.",
                "supporting_pages": [4],
                "passage_signatures": [[" " ]],
            }],
        }]})

        with self.assertRaisesRegex(ValueError, "non-empty strings"):
            load_evaluation_cases(path)

    def test_rejects_refusal_case_with_evidence_groups(self):
        path = self.write_cases(
            {
                "cases": [
                    {
                        "case_id": "R1",
                        "question": "Question?",
                        "expected_answer": "Insufficient evidence.",
                        "supporting_pages": [],
                        "evidence_groups": [
                            {
                                "claim": "Should not exist.",
                                "supporting_pages": [1],
                            }
                        ],
                        "should_refuse": True,
                    }
                ]
            }
        )

        with self.assertRaisesRegex(ValueError, "must not declare evidence groups"):
            load_evaluation_cases(path)


if __name__ == "__main__":
    unittest.main()
