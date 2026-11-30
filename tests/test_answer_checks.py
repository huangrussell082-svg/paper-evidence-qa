import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from src.answer_checks import check_percentile_evidence, percentile_markers
from src.generator import OllamaGenerator
from src.prompt_builder import INSUFFICIENT_EVIDENCE_MESSAGE
from compare_cross_document_evidence import request_answer


class PercentileEvidenceTests(unittest.TestCase):
    def sources(self, text):
        return [{"page_number": 3, "chunk_index": 1, "text": text}]

    def test_missing_percentiles_are_blocked_for_multiple_values(self):
        for value in ["90", "95", "99", "99.9"]:
            with self.subTest(value=value):
                result = check_percentile_evidence("What p" + value + " latency is reported?",
                                                  self.sources("Time 60.09 and accuracy 2.23"))
                self.assertTrue(result["blocked"])
                self.assertEqual(result["missing_percentiles"], ["p" + value])

    def test_aliases_and_decimal_spellings_are_equivalent(self):
        self.assertEqual(percentile_markers("p95, P 99.0 and 99.9th-percentile"), {"95", "99", "99.9"})
        self.assertFalse(check_percentile_evidence("What p99 latency?", self.sources("99th percentile latency is 10 ms."))["blocked"])
        self.assertFalse(check_percentile_evidence("What 95th-percentile latency?", self.sources("P95 is 12 ms."))["blocked"])

    def test_p50_can_use_an_explicit_median_marker(self):
        self.assertFalse(check_percentile_evidence("What is the p50 delay?", self.sources("Median delay is 12 ms."))["blocked"])

    def test_all_requested_markers_must_be_available(self):
        result = check_percentile_evidence("What are p95 and p99?", self.sources("p95 is 3 ms."))
        self.assertEqual(result["missing_percentiles"], ["p99"])

    def test_generic_numbers_page_numbers_and_accuracy_are_not_percentiles(self):
        result = check_percentile_evidence("What p99 latency?", self.sources("Page 99. Accuracy 99%. Time 2.23."))
        self.assertTrue(result["blocked"])

    def test_regular_questions_do_not_trigger_the_guard(self):
        self.assertFalse(check_percentile_evidence("Which training loss is used?", self.sources("Cross entropy."))["blocked"])

    def test_present_marker_is_not_claimed_to_prove_semantic_support(self):
        # Presence only allows model evaluation; it does not assert the answer.
        result = check_percentile_evidence("What p99 latency?", self.sources("p99 is discussed, but no measurement is supplied."))
        self.assertFalse(result["blocked"])

    def test_generator_refuses_missing_percentile_without_calling_model(self):
        client = Mock()
        generator = OllamaGenerator(client=client)
        answer = generator.generate("What measured p99 latency is reported?", self.sources("Time 2.23"))
        self.assertEqual(answer, INSUFFICIENT_EVIDENCE_MESSAGE)
        self.assertEqual(generator.last_answer_source, "evidence_guard")
        client.generate.assert_not_called()

    def test_supported_marker_still_uses_normal_generation(self):
        client = Mock()
        client.generate.return_value = SimpleNamespace(response="12 ms [Page 3].")
        answer = OllamaGenerator(client=client).generate("What p95 latency?", self.sources("p95 latency: 12 ms."))
        self.assertEqual(answer, "12 ms [Page 3].")
        client.generate.assert_called_once()

    def test_evaluation_path_uses_the_same_guard_and_marks_answer_origin(self):
        client = Mock()
        item = {"question": "What p99 latency?", "sources": self.sources("Time 2.23"), "prompt": "audited prompt"}
        result = request_answer(client, item)
        self.assertEqual(result["raw_answer"], INSUFFICIENT_EVIDENCE_MESSAGE)
        self.assertEqual(result["answer_source"], "evidence_guard")
        self.assertTrue(result["evidence_check"]["blocked"])
        client.generate.assert_not_called()


    def test_parameter_names_do_not_trigger_percentile_refusal(self):
        for question in (
            "How is parameter p2 defined?",
            "How is p2 defined?",
            "What does the p95 parameter control?",
        ):
            with self.subTest(question=question):
                client = Mock()
                client.generate.return_value = SimpleNamespace(response="A probability [Page 3].")
                sources = self.sources("Parameter p_2 is the probability of selecting the second action.")
                answer = OllamaGenerator(client=client).generate(question, sources)
                self.assertEqual(answer, "A probability [Page 3].")
                client.generate.assert_called_once()

    def test_low_percentile_with_explicit_statistical_context_is_still_guarded(self):
        for question in ("What is the p2 latency?", "What is the 2nd percentile latency?"):
            with self.subTest(question=question):
                self.assertTrue(check_percentile_evidence(question, self.sources("Mean latency is 2 ms."))["blocked"])

    def test_parameter_word_does_not_disable_a_separate_latency_question(self):
        check = check_percentile_evidence(
            "How is parameter p2 defined, and what p99 latency is reported?",
            self.sources("The second parameter selects an action."),
        )
        self.assertEqual(check["missing_percentiles"], ["p99"])

    def test_evaluation_and_application_share_parameter_disambiguation(self):
        client = Mock()
        client.generate.return_value = SimpleNamespace(response="A probability [Page 3].")
        item = {"question": "How is parameter p2 defined?",
                "sources": self.sources("Parameter p_2 is an action probability."),
                "prompt": "A frozen prompt about parameter p2."}
        record = request_answer(client, item)
        self.assertEqual(record["answer_source"], "ollama")
        self.assertEqual(record["raw_answer"], "A probability [Page 3].")
        client.generate.assert_called_once()
