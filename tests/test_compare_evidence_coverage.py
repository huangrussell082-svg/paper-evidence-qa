import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_evidence_coverage import audit_report, load_saved_results
from src.evaluation_cases import EvidenceGroup, EvaluationCase


class CompareEvidenceCoverageTests(unittest.TestCase):
    def test_audits_saved_passages_and_skips_refusal_cases(self):
        answerable = EvaluationCase(
            "Q1", "Question?", "Answer", [4],
            evidence_groups=[EvidenceGroup("Fact", [4], [["target fact"]])],
        )
        refusal = EvaluationCase("R1", "Refuse?", "Insufficient", [], should_refuse=True)
        payload = {"models": [{
            "model": "local:4b",
            "evidence_strategy": "diversity",
            "results": [
                {"case_id": "Q1", "question": "Question?", "retrieved_sources": [
                    {"page_number": 4, "chunk_index": 2, "text": "Different fact."},
                ]},
                {"case_id": "R1", "question": "Refuse?", "retrieved_sources": []},
            ],
        }]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            saved = load_saved_results(path, [answerable, refusal], "local:4b", "diversity")
            audit = audit_report([answerable, refusal], saved, 3)

        self.assertEqual(audit["summary"]["answerable_cases"], 1)
        self.assertEqual(audit["summary"]["page_covered_claims"], 1)
        self.assertEqual(audit["summary"]["passage_covered_claims"], 0)

    def test_rejects_unannotated_case(self):
        case = EvaluationCase(
            "Q1", "Question?", "Answer", [4],
            evidence_groups=[EvidenceGroup("Fact", [4])],
        )
        saved = {"Q1": {"retrieved_sources": [{"page_number": 4, "text": "Fact"}]}}

        with self.assertRaisesRegex(ValueError, "passage_signatures"):
            audit_report([case], saved, 3)


if __name__ == "__main__":
    unittest.main()
