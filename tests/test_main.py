from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import main as application


class MainTests(unittest.TestCase):
    def test_parse_args_accepts_pdf_path(self):
        args = application.parse_args(["--pdf", "example.pdf"])

        self.assertEqual(args.pdf, Path("example.pdf"))
        self.assertFalse(args.expand_evidence)
        expanded = application.parse_args(["--pdf", "example.pdf", "--expand-evidence"])
        self.assertTrue(expanded.expand_evidence)

    def test_reports_missing_pdf(self):
        with TemporaryDirectory() as directory:
            missing_pdf = Path(directory) / "missing.pdf"
            output = StringIO()

            with redirect_stdout(output):
                application.main(["--pdf", str(missing_pdf)])

        self.assertIn("PDF not found:", output.getvalue())

    def test_rejects_existing_non_pdf_file(self):
        with TemporaryDirectory() as directory:
            text_file = Path(directory) / "notes.txt"
            text_file.write_text("not a PDF", encoding="utf-8")
            output = StringIO()

            with redirect_stdout(output):
                application.main(["--pdf", str(text_file)])

        self.assertIn("Input file must be a PDF:", output.getvalue())

    @patch("main.extract_pages")
    def test_reports_pdf_without_extractable_text(self, extract_pages):
        extract_pages.return_value = [{"page_number": 1, "text": ""}]

        with TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "scan.pdf"
            pdf_path.touch()
            output = StringIO()

            with redirect_stdout(output):
                application.main(["--pdf", str(pdf_path)])

        self.assertIn("may be scanned and require OCR", output.getvalue())

    def test_runs_pipeline_offline_with_test_doubles(self):
        self._assert_pipeline(expand=False)

    def test_expansion_passes_same_page_chunks_to_generator(self):
        self._assert_pipeline(expand=True)

    def test_expansion_reports_zero_when_no_extra_chunk_is_available(self):
        self._assert_pipeline(expand=True, extra_available=False)

    @patch("builtins.input", side_effect=["What is reported?", ""])
    @patch("main.OllamaGenerator")
    @patch("main.RerankingRetriever")
    @patch("main.HybridRetriever")
    @patch("main.chunk_pages")
    @patch("main.extract_pages")
    def _assert_pipeline(
        self,
        extract_pages,
        chunk_pages,
        hybrid_class,
        reranker_class,
        generator_class,
        _input,
        *,
        expand,
        extra_available=True,
    ):
        extract_pages.return_value = [
            {"page_number": 1, "text": "Evidence from the paper."}
        ]
        hybrid_class.return_value = SimpleNamespace(
            semantic=SimpleNamespace(chunks=[{"text": "Evidence"}]),
            rrf_k=1,
            fusion_depth=10,
        )
        result = {
            "page_number": 1,
            "chunk_index": 1,
            "text": "Evidence from the paper.",
            "tfidf_rank": 1,
            "tfidf_score": 0.8,
            "embedding_rank": 1,
            "embedding_score": 0.9,
            "rrf_score": 1.0,
            "rerank_score": 0.95,
        }
        supplement = {
            "page_number": 1, "chunk_index": 2, "text": "An additional fact."
        }
        other_page = {
            "page_number": 2, "chunk_index": 1, "text": "An unrelated page."
        }
        chunk_pages.return_value = [result, other_page]
        if extra_available:
            chunk_pages.return_value.append(supplement)
        reranker_class.return_value.search.return_value = [result]
        generator_class.return_value = Mock(
            model="test-model",
            last_answer_source="ollama",
            generate=Mock(return_value="Grounded answer [Page 1]."),
        )

        with TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "paper.pdf"
            pdf_path.touch()
            output = StringIO()
            argv = ["--pdf", str(pdf_path)]
            if expand:
                argv.append("--expand-evidence")

            with redirect_stdout(output):
                application.main(argv)

        hybrid_class.assert_called_once_with(chunk_pages.return_value, exclude_references=False)
        reranker_class.return_value.search.assert_called_once_with(
            "What is reported?",
            top_k=application.ANSWER_TOP_K,
        )
        added = expand and extra_available
        generator_class.return_value.generate.assert_called_once_with(
            "What is reported?",
            [result, supplement] if added else [result],
        )
        displayed = output.getvalue()
        self.assertEqual("[Supplement] Page 1" in displayed, added)
        mode = "Top 3 + same-page expansion" if expand else "Top 3 (default)"
        self.assertIn(f"Evidence mode = {mode}", displayed)
        self.assertEqual("Enable same-page expansion by adding" in displayed, not expand)
        count = 2 if added else 1
        words = 7 if added else 4
        self.assertIn(
            f"Selected evidence = {count} passages, {words} words, pages [1].",
            displayed,
        )
        if expand:
            self.assertIn(f"Same-page expansion added {int(added)} passage(s).", displayed)
        self.assertIn(
            "--- Answer (test-model) ---\nGrounded answer [Page 1].",
            displayed,
        )


if __name__ == "__main__":
    unittest.main()
