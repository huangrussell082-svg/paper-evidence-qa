import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from compare_cross_document_evidence import (
    BASE, EXPANDED, check_freeze, digest, evidence_inputs, freeze_top3,
    request_answer, run_ab, validate_saved, write_new,
)
from src.evaluation_cases import EvaluationCase, EvidenceGroup
from src.prompt_builder import build_answer_prompt


class FakeClient:
    def __init__(self, fail_at=(), empty=False, interrupt_at=None):
        self.calls = []
        self.fail_at = set(fail_at)
        self.empty = empty
        self.interrupt_at = interrupt_at

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        number = len(self.calls)
        if number == self.interrupt_at:
            raise KeyboardInterrupt()
        if number in self.fail_at:
            raise ConnectionError("test connection failure")
        return SimpleNamespace(
            response="" if self.empty else "Evidence [Page 1].",
            prompt_eval_count=200, eval_count=10, done_reason="stop",
        )


class CrossDocumentEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"page_number": 1, "chunk_index": i, "text": f"Evidence part {i}."}
            for i in range(1, 5)
        ] + [{"page_number": 2, "chunk_index": 1, "text": "Other page."}]
        self.case = EvaluationCase(
            "S", "Explain the evidence?", "SECRET_GOLD_ANSWER", [1],
            evidence_groups=[EvidenceGroup("SECRET_GOLD_CLAIM", [1], [["Evidence part 4."]])],
        )
        self.fixed = {"S": self.chunks[:3]}

    def records(self):
        class Retriever:
            def __init__(inner):
                inner.calls = []
            def search(inner, query, top_k):
                inner.calls.append((query, top_k))
                return self.chunks[:3]
        retriever = Retriever()
        records = freeze_top3([("S", self.case.question)], retriever)
        self.assertEqual(retriever.calls, [(self.case.question, 3)])
        return records

    def test_freezes_once_and_rejects_tampered_saved_baselines(self):
        records = self.records()
        selected = validate_saved(records, [("S", self.case.question)], self.chunks)
        self.assertEqual([s["text"] for s in selected["S"]], [s["text"] for s in self.chunks[:3]])
        changes = [
            lambda rs: rs.append(copy.deepcopy(rs[0])),
            lambda rs: rs[0].update(question="Changed question"),
            lambda rs: rs[0]["sources"].pop(),
            lambda rs: rs[0]["sources"][0].update(text="changed"),
            lambda rs: rs[0]["sources"].__setitem__(1, copy.deepcopy(rs[0]["sources"][0])),
        ]
        for change in changes:
            with self.subTest(change=change):
                altered = copy.deepcopy(records)
                change(altered)
                with self.assertRaises(ValueError):
                    validate_saved(altered, [("S", self.case.question)], self.chunks)

    def test_rejects_rehashed_text_not_present_in_pdf(self):
        records = self.records()
        source = records[0]["sources"][0]
        source.update(text="forged", text_sha256=digest(b"forged"))
        with self.assertRaisesRegex(ValueError, "does not match PDF"):
            validate_saved(records, [("S", self.case.question)], self.chunks)

    def test_current_prompt_and_fixed_prefix_are_used_for_both_modes(self):
        inputs = evidence_inputs(self.case.question, self.fixed["S"], self.chunks)
        self.assertEqual(inputs[BASE]["sources"], self.fixed["S"])
        self.assertEqual(inputs[EXPANDED]["sources"][:3], self.fixed["S"])
        self.assertEqual(inputs[EXPANDED]["sources"][3:], self.chunks[3:4])
        for item in inputs.values():
            self.assertEqual(item["prompt"], build_answer_prompt(self.case.question, item["sources"]))
            self.assertEqual(item["prompt_sha256"], digest(item["prompt"].encode("utf-8")))

    def test_model_boundary_excludes_gold_and_preserves_app_options(self):
        client = FakeClient()
        inputs = evidence_inputs(self.case.question, self.fixed["S"], self.chunks)
        request_answer(client, inputs[BASE])
        call = client.calls[0]
        self.assertEqual(call["model"], "qwen3.5:4b")
        self.assertEqual(call["options"], {"num_ctx": 4096, "temperature": 0.0})
        self.assertIs(call["think"], False)
        self.assertIs(call["stream"], False)
        self.assertNotIn("SECRET_GOLD", json.dumps(call))
        self.assertNotIn("should_refuse", json.dumps(call))

    def test_empty_response_keeps_inputs_metrics_and_error(self):
        item = evidence_inputs(self.case.question, self.fixed["S"], self.chunks)[BASE]
        record = request_answer(FakeClient(empty=True), item)
        self.assertIn("empty answer", record["error"])
        self.assertEqual(record["prompt"], item["prompt"])
        self.assertEqual(record["prompt_eval_count"], 200)

    def test_counts_do_not_claim_input_was_not_truncated(self):
        item = evidence_inputs(self.case.question, self.fixed["S"], self.chunks)[BASE]
        record = request_answer(FakeClient(), item)
        self.assertFalse(record["window_audit"]["input_truncation_verified_absent"])

    def test_request_failure_is_retained_and_later_pairs_still_run(self):
        client = FakeClient(fail_at=[3])
        with TemporaryDirectory() as directory:
            output = Path(directory) / "run.json"
            report = run_ab([self.case], self.fixed, self.chunks, client, output, {})
            saved = json.loads(output.read_text(encoding="utf-8"))
            journal = [json.loads(line) for line in output.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(report["run_status"], "complete_with_errors")
        self.assertEqual(len(report["results"]), 4)
        self.assertEqual(len(client.calls), 6)
        self.assertEqual(len(journal), 7)
        self.assertEqual(saved["results"][0]["sources"], report["planned_inputs"]["S"][BASE]["sources"])
        self.assertIn("test connection failure", saved["results"][0]["error"])
        self.assertEqual([r["variant"] for r in report["results"]], [BASE, EXPANDED, EXPANDED, BASE])
        self.assertTrue(all("SECRET_GOLD" not in json.dumps(call) for call in client.calls))
        self.assertEqual(report["results"][1]["passage_coverage"]["passage_covered_claims"], 1)
        self.assertEqual(report["results"][3]["passage_coverage"]["passage_covered_claims"], 0)

    def test_failed_warmup_is_saved_without_starting_scored_requests(self):
        client = FakeClient(fail_at=[1])
        with TemporaryDirectory() as directory:
            output = Path(directory) / "run.json"
            report = run_ab([self.case], self.fixed, self.chunks, client, output, {})
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["run_status"], "warmup_failed")
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(report["results"], [])

    def test_interruption_preserves_warmups_and_run_state(self):
        client = FakeClient(interrupt_at=3)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "run.json"
            with self.assertRaises(KeyboardInterrupt):
                run_ab([self.case], self.fixed, self.chunks, client, output, {})
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["run_status"], "interrupted")
            self.assertEqual(len(report["warmups"]), 2)
            self.assertEqual(len(output.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()), 3)

    def test_existing_result_or_journal_is_preserved_without_model_calls(self):
        for suffix in [".json", ".jsonl"]:
            with self.subTest(suffix=suffix), TemporaryDirectory() as directory:
                output = Path(directory) / "run.json"
                existing = output.with_suffix(suffix)
                existing.write_text("existing experiment", encoding="utf-8")
                client = FakeClient()
                with self.assertRaises(FileExistsError):
                    run_ab([self.case], self.fixed, self.chunks, client, output, {})
                self.assertEqual(existing.read_text(encoding="utf-8"), "existing experiment")
                self.assertEqual(client.calls, [])

    def test_exclusive_writer_never_overwrites_previous_experiment(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            write_new(path, {"original": True})
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                write_new(path, {"original": False})
            self.assertEqual(path.read_bytes(), before)

    def freeze_fixture(self, directory):
        root = Path(directory)
        (root / "src").mkdir()
        for name in ["main.py", "requirements.txt", "src/example.py"]:
            (root / name).write_text("original\n", encoding="utf-8")
        pdf = root / "paper.pdf"
        pdf.write_bytes(b"pinned PDF bytes")
        cases = root / "cases.json"
        cases.write_text(json.dumps({"source": {"pdf_sha256": digest(pdf.read_bytes())}}), encoding="utf-8")
        sentinel = {"page_number": 1, "chunk_index": 1, "text": "__SOURCE__"}
        production = {
            name: {"sha256": digest((root / name).read_bytes())}
            for name in ["main.py", "requirements.txt", "src/example.py"]
        }
        manifest = {
            "pdf": {"sha256": digest(pdf.read_bytes())},
            "cases": {"sha256": digest(cases.read_bytes())},
            "production_files": production,
            "prompt_fingerprint": {
                "question_sentinel": "__QUESTION__", "source_sentinel": sentinel,
                "rendered_utf8_sha256": digest(build_answer_prompt("__QUESTION__", [sentinel]).encode("utf-8")),
            },
        }
        protocol = root / "protocol.md"
        fence = chr(96) * 3
        protocol.write_text(fence + "json\n" + json.dumps(manifest) + "\n" + fence, encoding="utf-8")
        return root, pdf, cases, protocol

    def test_preregistration_checks_production_cases_pdf_and_prompt(self):
        for change in ["none", "main.py", "cases.json", "paper.pdf", "prompt"]:
            with self.subTest(change=change), TemporaryDirectory() as directory:
                root, pdf, cases, protocol = self.freeze_fixture(directory)
                if change == "prompt":
                    protocol.write_text(protocol.read_text().replace("__QUESTION__", "__CHANGED__"), encoding="utf-8")
                elif change != "none":
                    with (root / change).open("ab") as stream:
                        stream.write(b" ")
                if change == "none":
                    info = check_freeze(root, pdf, cases, protocol)
                    self.assertEqual(info["protocol_sha256"], digest(protocol.read_bytes()))
                else:
                    with self.assertRaises(ValueError):
                        check_freeze(root, pdf, cases, protocol)


    def test_oversized_frozen_input_keeps_the_error_without_calling_model(self):
        client = FakeClient()
        item = evidence_inputs("Explain the evidence?", self.fixed["S"], self.chunks)[BASE]
        item["prompt"] = "evidence " * 8000
        record = request_answer(client, item)
        self.assertEqual(client.calls, [])
        self.assertEqual(record["prompt"], item["prompt"])
        self.assertEqual(record["answer_source"], "input_size_guard")
        self.assertIn("Prompt is too large", record["error"])
        self.assertNotIn("raw_answer", record)

if __name__ == "__main__":
    unittest.main()
