import unittest

from compare_generators import (
    build_evidence_sets,
    citation_format_details,
    console_safe_text,
    evaluate_answer,
    extract_cited_pages,
    extract_final_answer,
    make_summary,
)
from src.evaluation_cases import EvaluationCase
from src.prompt_builder import INSUFFICIENT_EVIDENCE_MESSAGE


class CompareGeneratorsTests(unittest.TestCase):
    def make_case(self, should_refuse: bool = False) -> EvaluationCase:
        return EvaluationCase(
            case_id="T1",
            question="Test question?",
            expected_answer=(
                INSUFFICIENT_EVIDENCE_MESSAGE
                if should_refuse
                else "Expected answer."
            ),
            supporting_pages=[] if should_refuse else [2],
            should_refuse=should_refuse,
        )

    def make_results(self) -> list[dict]:
        return [
            {
                "page_number": 2,
                "chunk_index": 1,
                "text": "Supporting evidence.",
            },
            {
                "page_number": 10,
                "chunk_index": 1,
                "text": "More supporting evidence.",
            },
        ]

    def test_extracts_final_answer_after_thinking(self):
        final, thinking_detected = extract_final_answer(
            "<think>Reasoning with [Page 99].</think>\n"
            "Final claim [Page 2]."
        )

        self.assertTrue(thinking_detected)
        self.assertEqual(final, "Final claim [Page 2].")

    def test_console_safe_text_replaces_unsupported_windows_characters(self):
        import compare_generators

        original_platform = compare_generators.sys.platform
        compare_generators.sys.platform = "win32"
        try:
            safe = console_safe_text("learning rate 10⁻⁵")
        finally:
            compare_generators.sys.platform = original_platform

        self.assertNotIn("⁻", safe)
        self.assertTrue(safe.startswith("learning rate 10"))

    def test_builds_reranker_and_diversity_sets_from_same_candidates(self):
        candidates = [
            {
                "page_number": 36,
                "chunk_index": 1,
                "rrf_score": 0.20,
                "text": "reranker first",
            },
            {
                "page_number": 20,
                "chunk_index": 1,
                "rrf_score": 0.30,
                "text": "reranker second",
            },
            {
                "page_number": 10,
                "chunk_index": 1,
                "rrf_score": 0.60,
                "text": "rrf first",
            },
            {
                "page_number": 19,
                "chunk_index": 1,
                "rrf_score": 0.50,
                "text": "rrf second",
            },
        ]

        evidence_sets = build_evidence_sets(
            candidates,
            top_k=3,
            strategies=["reranker", "diversity", "reranker"],
        )

        self.assertEqual(list(evidence_sets), ["reranker", "diversity"])
        self.assertEqual(
            [item["page_number"] for item in evidence_sets["reranker"]],
            [36, 20, 10],
        )
        self.assertEqual(
            [item["page_number"] for item in evidence_sets["diversity"]],
            [36, 10, 19],
        )
        evidence_sets["reranker"][0]["text"] = "changed"
        self.assertEqual(candidates[0]["text"], "reranker first")

    def test_rejects_unknown_evidence_strategy(self):
        with self.assertRaisesRegex(ValueError, "Unknown evidence strategy"):
            build_evidence_sets([], top_k=3, strategies=["unknown"])

    def test_preserves_plain_and_malformed_answers(self):
        plain, plain_detected = extract_final_answer("  Plain answer.  ")
        malformed, malformed_detected = extract_final_answer(
            "<think>Unclosed reasoning."
        )

        self.assertEqual(plain, "Plain answer.")
        self.assertFalse(plain_detected)
        self.assertEqual(malformed, "<think>Unclosed reasoning.")
        self.assertTrue(malformed_detected)

    def test_citations_use_final_answer_only(self):
        record = evaluate_answer(
            self.make_case(),
            "<think>Consider [Page 99].</think>\n"
            "Supported fact [Page 2].",
            self.make_results(),
            1.25,
        )

        self.assertEqual(record["answer"], "Supported fact [Page 2].")
        self.assertIn("[Page 99]", record["raw_answer"])
        self.assertEqual(record["cited_pages"], [2])
        self.assertEqual(record["citations_outside_retrieval"], [])
        self.assertTrue(record["citation_format_compliant"])
        self.assertTrue(record["thinking_detected"])

    def test_detects_unexpected_and_required_refusals_after_thinking(self):
        raw_answer = (
            "<think>The sources are insufficient.</think>\n"
            f"{INSUFFICIENT_EVIDENCE_MESSAGE}"
        )

        unexpected = evaluate_answer(
            self.make_case(),
            raw_answer,
            self.make_results(),
            1.0,
        )
        required = evaluate_answer(
            self.make_case(should_refuse=True),
            raw_answer,
            self.make_results(),
            1.0,
        )

        self.assertTrue(unexpected["is_refusal"])
        self.assertFalse(unexpected["refusal_correct"])
        self.assertTrue(required["is_refusal"])
        self.assertTrue(required["exact_refusal"])
        self.assertTrue(required["refusal_correct"])

    def test_refusal_after_other_text_fails_refusal_behavior_check(self):
        answer = f"Completeness is 100% [Page 2].\n\n{INSUFFICIENT_EVIDENCE_MESSAGE}"
        records = [
            evaluate_answer(self.make_case(should_refuse=required), answer, self.make_results(), 1.0)
            for required in (False, True)
        ]

        for record in records:
            self.assertEqual(record["answer"], answer)
            self.assertTrue(record["refusal_after_text"])
            self.assertFalse(record["exact_refusal"])
            self.assertFalse(record["refusal_correct"])
        self.assertEqual(make_summary(records)["refusals_after_text"], 2)

    def test_flags_nonstandard_citation_forms(self):
        answer = (
            "One [Source 1 | Page 2]. "
            "Two [Page 10, Page 20]. "
            "Three [Page 35]."
        )

        cited_pages = extract_cited_pages(answer)
        compliant, invalid_formats = citation_format_details(answer)

        self.assertEqual(cited_pages, [2, 10, 20, 35])
        self.assertFalse(compliant)
        self.assertEqual(
            invalid_formats,
            ["[Source 1 | Page 2]", "[Page 10, Page 20]"],
        )

    def test_summary_reports_thinking_refusal_and_format_metrics(self):
        answerable = evaluate_answer(
            self.make_case(),
            "<think>Reasoning.</think>\nSupported [Page 2].",
            self.make_results(),
            2.0,
        )
        unexpected_refusal = evaluate_answer(
            self.make_case(),
            INSUFFICIENT_EVIDENCE_MESSAGE,
            self.make_results(),
            1.0,
        )
        required_refusal = evaluate_answer(
            self.make_case(should_refuse=True),
            INSUFFICIENT_EVIDENCE_MESSAGE,
            self.make_results(),
            1.0,
        )

        summary = make_summary(
            [answerable, unexpected_refusal, required_refusal]
        )

        self.assertEqual(summary["completed_cases"], 3)
        self.assertEqual(summary["refusal_behavior_passes"], 2)
        self.assertEqual(summary["unexpected_refusals"], 1)
        self.assertEqual(summary["required_refusals_passed"], 1)
        self.assertEqual(summary["answers_with_thinking"], 1)
        self.assertEqual(summary["answers_with_page_citations"], 1)
        self.assertEqual(summary["citation_format_compliant_answers"], 1)


    def test_summary_excludes_application_refusals_from_model_latency(self):
        from src.prompt_builder import INSUFFICIENT_EVIDENCE_MESSAGE
        model = evaluate_answer(self.make_case(), "Answer [Page 2].", self.make_results(), 2.0)
        guard = evaluate_answer(self.make_case(True), INSUFFICIENT_EVIDENCE_MESSAGE, self.make_results(), 100.0)
        model["answer_source"] = "ollama"
        guard["answer_source"] = "evidence_guard"
        summary = make_summary([model, guard])
        self.assertEqual(summary["completed_cases"], 2)
        self.assertEqual(summary["model_answers_completed"], 1)
        self.assertEqual(summary["guard_responses"], 1)
        self.assertEqual(summary["total_generation_seconds"], 2.0)
        self.assertEqual(summary["median_generation_seconds"], 2.0)


    def test_format_check_is_shared_and_rejects_mixed_or_unbracketed_references(self):
        from src.answer_checks import citation_format_details as shared_check
        self.assertIs(citation_format_details, shared_check)
        for answer in (
            "A fact (Page 2).",
            "One [Page 2]. Another (Page 10).",
            "A fact [page 2].",
            "A fact [ Page 2 ].",
            "A fact [Page 0].",
        ):
            with self.subTest(answer=answer):
                compliant, invalid = citation_format_details(answer)
                self.assertFalse(compliant)
                self.assertTrue(invalid)
        self.assertEqual(citation_format_details("One [Page 2]. Two [Page 10]."), (True, []))

if __name__ == "__main__":
    unittest.main()
