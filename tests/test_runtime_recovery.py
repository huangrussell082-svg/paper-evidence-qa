from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pypdf import PdfWriter
import main as application


class RuntimeRecoveryTests(unittest.TestCase):
    def test_empty_pdf_reports_read_failure_without_loading_models(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "empty.pdf"
            path.touch()
            output = StringIO()
            with patch("main.HybridRetriever") as hybrid, redirect_stdout(output):
                status = application.main(["--pdf", str(path)])
            self.assertEqual(status, 1)
            hybrid.assert_not_called()
        self.assertIn("Could not read PDF:", output.getvalue())

    def test_encrypted_pdf_reports_password_requirement(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "encrypted.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=100, height=100)
            writer.encrypt("test-only-passphrase")
            writer.write(path)
            output = StringIO()
            with patch("main.HybridRetriever") as hybrid, redirect_stdout(output):
                status = application.main(["--pdf", str(path)])
            self.assertEqual(status, 1)
            hybrid.assert_not_called()
        self.assertIn("encrypted or requires a password", output.getvalue())

    def test_read_permission_failure_is_reported_without_traceback(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "paper.pdf"
            path.touch()
            output = StringIO()
            with patch("main.extract_pages", side_effect=PermissionError("access denied")), redirect_stdout(output):
                self.assertEqual(application.main(["--pdf", str(path)]), 1)
        self.assertIn("Could not read PDF:", output.getvalue())

    def test_model_initialization_failure_is_reported(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "paper.pdf"
            path.touch()
            output = StringIO()
            with patch("main.extract_pages", return_value=[{"page_number":1,"text":"Evidence."}]), \
                 patch("main.HybridRetriever", side_effect=RuntimeError("cached model unavailable")), \
                 redirect_stdout(output):
                self.assertEqual(application.main(["--pdf", str(path)]), 1)
        self.assertIn("Could not prepare local models:", output.getvalue())

    def run_session(self, inputs, search_error=None, generation_error=None, generator=None):
        result = {
            "page_number":1,"chunk_index":1,"text":"Evidence.",
            "tfidf_rank":1,"tfidf_score":0.8,"embedding_rank":1,"embedding_score":0.9,
            "rrf_score":1.0,"rerank_score":0.9,
        }
        ranker = Mock()
        ranker.search.return_value = [result]
        if search_error:
            ranker.search.side_effect = search_error
        if generator is None:
            generator = Mock(model="test-model")
            generator.generate.return_value = "Evidence [Page 1]."
        if generation_error:
            generator.generate.side_effect = generation_error
        hybrid = SimpleNamespace(semantic=SimpleNamespace(chunks=[result]), rrf_k=1, fusion_depth=10)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "paper.pdf"
            path.touch()
            output = StringIO()
            with patch("main.extract_pages", return_value=[{"page_number":1,"text":"Evidence."}]), \
                 patch("main.HybridRetriever", return_value=hybrid), \
                 patch("main.RerankingRetriever", return_value=ranker), \
                 patch("main.OllamaGenerator", return_value=generator), \
                 patch("builtins.input", side_effect=inputs), redirect_stdout(output):
                status = application.main(["--pdf", str(path)])
        return status, output.getvalue()

    def test_eof_and_keyboard_interrupt_exit_cleanly(self):
        for event in [EOFError(), KeyboardInterrupt()]:
            with self.subTest(event=type(event).__name__):
                status, output = self.run_session([event])
                self.assertEqual(status, 0)
                self.assertIn("Session ended.", output)

    def test_retrieval_failure_returns_to_the_question_loop(self):
        status, output = self.run_session(["question", ""], search_error=RuntimeError("score failure"))
        self.assertEqual(status, 0)
        self.assertIn("Retrieval failed:", output)

    def test_ollama_connection_failure_returns_to_the_question_loop(self):
        status, output = self.run_session(["question", ""], generation_error=ConnectionError("server unavailable"))
        self.assertEqual(status, 0)
        self.assertIn("Selected evidence", output)
        self.assertIn("Generation failed:", output)
        self.assertNotIn("--- Answer (", output)

    def test_outside_page_reference_is_flagged_and_next_question_still_runs(self):
        generator = Mock(model="test-model")
        generator.generate.side_effect = [
            "Two page references [Page 1], [Page 6].",
            "Supported answer [Page 1].",
        ]
        warnings = StringIO()
        with redirect_stderr(warnings):
            status, output = self.run_session(
                ["first question", "second question", ""], generator=generator,
            )

        self.assertEqual(status, 0)
        self.assertIn("Two page references [Page 1], [Page 6].", output)
        self.assertIn("Supported answer [Page 1].", output)
        self.assertIn("Citation warning: pages [6] are outside the supplied evidence.", warnings.getvalue())
        self.assertEqual(warnings.getvalue().count("Citation warning:"), 1)

    def test_missing_page_reference_is_flagged_but_standard_refusal_is_not(self):
        from src.prompt_builder import INSUFFICIENT_EVIDENCE_MESSAGE

        generator = Mock(model="test-model")
        generator.generate.side_effect = [
            "This answer omits its citation.",
            INSUFFICIENT_EVIDENCE_MESSAGE,
            "Supported answer [Page 1].",
        ]
        warnings = StringIO()
        with redirect_stderr(warnings):
            status, output = self.run_session(
                ["first question", "second question", "third question", ""], generator=generator,
            )

        self.assertEqual(status, 0)
        self.assertIn("This answer omits its citation.", output)
        self.assertIn(INSUFFICIENT_EVIDENCE_MESSAGE, output)
        self.assertIn("Supported answer [Page 1].", output)
        self.assertIn("Citation warning: the answer has no physical page reference.", warnings.getvalue())
        self.assertEqual(warnings.getvalue().count("Citation warning:"), 1)

    def test_warns_when_model_appends_standard_refusal_to_an_answer(self):
        from src.prompt_builder import INSUFFICIENT_EVIDENCE_MESSAGE

        generator = Mock(model="test-model")
        mixed = f"Completeness is 100% [Page 1].\n\n{INSUFFICIENT_EVIDENCE_MESSAGE}"
        generator.generate.side_effect = [mixed, INSUFFICIENT_EVIDENCE_MESSAGE, "Supported [Page 1]."]
        warnings = StringIO()
        with redirect_stderr(warnings):
            status, output = self.run_session(
                ["first question", "second question", "third question", ""], generator=generator,
            )

        self.assertEqual(status, 0)
        self.assertIn(mixed, output)
        self.assertIn("Supported [Page 1].", output)
        self.assertEqual(warnings.getvalue().count("Answer warning:"), 1)
        self.assertNotIn("Citation warning:", warnings.getvalue())

    def test_labels_identical_refusals_by_their_actual_source(self):
        from src.generator import OllamaGenerator
        from src.prompt_builder import INSUFFICIENT_EVIDENCE_MESSAGE

        client = Mock()
        client.generate.return_value = SimpleNamespace(
            response=INSUFFICIENT_EVIDENCE_MESSAGE,
        )
        model_question = "What was the training budget?"
        status, output = self.run_session(
            ["What measured p99 latency is reported?", model_question, ""],
            generator=OllamaGenerator(model="test-model", client=client),
        )

        self.assertEqual(status, 0)
        self.assertNotIn("Evidence sent to model", output)
        self.assertIn(
            f"--- Answer (local evidence rule) ---\n{INSUFFICIENT_EVIDENCE_MESSAGE}",
            output,
        )
        self.assertIn(
            f"--- Answer (test-model) ---\n{INSUFFICIENT_EVIDENCE_MESSAGE}",
            output,
        )
        client.generate.assert_called_once()
        self.assertIn(model_question, client.generate.call_args.kwargs["prompt"])


    def test_overlong_question_is_rejected_and_next_question_still_runs(self):
        from src.generator import OllamaGenerator
        client = Mock()
        client.generate.return_value = SimpleNamespace(response="Recovered [Page 1].")
        status, output = self.run_session(
            ["method " * 8000, "Explain the method?", ""],
            generator=OllamaGenerator(client=client),
        )
        self.assertEqual(status, 0)
        self.assertIn("Question rejected:", output)
        self.assertIn("Recovered [Page 1].", output)
        client.generate.assert_called_once()

    def test_nonstandard_citations_are_flagged_while_original_answers_are_preserved(self):
        generator = Mock(model="test-model")
        answers = ["A fact (Page 1).", "One [Page 1]. Two (Page 1).", "Supported [Page 1]."]
        generator.generate.side_effect = answers
        warnings = StringIO()
        with redirect_stderr(warnings):
            status, output = self.run_session(["first?", "second?", "third?", ""], generator=generator)
        self.assertEqual(status, 0)
        for answer in answers:
            self.assertIn(answer, output)
        self.assertEqual(warnings.getvalue().count("Citation format warning:"), 2)
