"""Freeze Reranker Top 3, then compare current-prompt evidence modes.

No model downloads or service startup. Reference annotations are used only
after evidence selection and generation. Historical runners remain unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

from httpx import TransportError
from ollama import Client, ResponseError

from compare_generators import evaluate_answer, make_summary
from compare_same_page_expansion import BASE, EXPANDED, VARIANTS, passage_coverage, variant_order
from src.chunker import chunk_pages
from src.context_builder import build_context
from src.evaluation_cases import load_evaluation_cases
from src.evidence_selector import expand_same_page, word_count
from src.generator import (
    DEFAULT_CONTEXT_LENGTH, DEFAULT_GENERATION_MODEL_NAME,
    DEFAULT_OLLAMA_HOST, DEFAULT_TEMPERATURE, validate_prompt_size,
)
from src.pdf_reader import extract_pages
from src.prompt_builder import build_answer_prompt, INSUFFICIENT_EVIDENCE_MESSAGE
from src.reranker import DEFAULT_RERANKER_MODEL_NAME
from src.retriever import DEFAULT_MODEL_NAME, DEFAULT_MODEL_REVISION, load_embedding_model
from src.answer_checks import check_percentile_evidence

ROOT = Path(__file__).resolve().parent
REPEATS = 2
RESPONSE_FIELDS = (
    "prompt_eval_count", "eval_count", "load_duration", "prompt_eval_duration",
    "eval_duration", "total_duration", "done_reason", "thinking",
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(payload: dict) -> bytes:
    return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def write_new(path: Path, payload: dict) -> None:
    """Exclusive creation: a previous experiment must never be overwritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(json_bytes(payload))


def check_freeze(root: Path, pdf: Path, cases: Path, protocol: Path | None) -> dict:
    """Verify actual file bytes before loading retrieval or generation models."""
    case_payload = json.loads(cases.read_text(encoding="utf-8"))
    pdf_hash, cases_hash = digest(pdf.read_bytes()), digest(cases.read_bytes())
    if case_payload.get("source", {}).get("pdf_sha256", "").lower() != pdf_hash:
        raise ValueError("PDF does not match the case file's pinned SHA-256.")
    paths = [root / "main.py", root / "requirements.txt", *sorted((root / "src").glob("*.py"))]
    production = {p.relative_to(root).as_posix(): digest(p.read_bytes()) for p in paths}
    result = {
        "pdf_sha256": pdf_hash, "cases_sha256": cases_hash,
        "production_sha256": production,
        "harness_sha256": digest(Path(__file__).read_bytes()),
        "evaluation_dependencies_sha256": {
            name: digest((Path(__file__).resolve().parent / name).read_bytes())
            for name in ("compare_generators.py", "compare_prompt_variants.py", "compare_same_page_expansion.py")
        },
        "protocol_sha256": None,
    }
    if protocol is not None:
        text = protocol.read_text(encoding="utf-8")
        fence = chr(96) * 3
        manifest = json.loads(text.split(fence + "json\n", 1)[1].split("\n" + fence, 1)[0])
        if manifest["pdf"]["sha256"] != pdf_hash or manifest["cases"]["sha256"] != cases_hash:
            raise ValueError("PDF or cases changed after preregistration.")
        expected = {name: record["sha256"] for name, record in manifest["production_files"].items()}
        if production != expected:
            raise ValueError("Production files changed after preregistration.")
        sentinel = manifest["prompt_fingerprint"]
        prompt = build_answer_prompt(sentinel["question_sentinel"], [sentinel["source_sentinel"]])
        if digest(prompt.encode("utf-8")) != sentinel["rendered_utf8_sha256"]:
            raise ValueError("Rendered production prompt changed after preregistration.")
        result["protocol_sha256"] = digest(protocol.read_bytes())
    return result


def local_runtime() -> dict:
    packages = ["numpy", "ollama", "pypdf", "scikit-learn", "sentence-transformers",
                "transformers", "huggingface-hub", "torch"]
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")))
    hub = Path(os.environ.get("HF_HUB_CACHE", str(hf_home / "hub")))
    embedding_cache = hub / ("models--" + DEFAULT_MODEL_NAME.replace("/", "--"))
    embedding_config = embedding_cache / "snapshots" / DEFAULT_MODEL_REVISION / "config.json"
    reranker_cache = hub / ("models--" + DEFAULT_RERANKER_MODEL_NAME.replace("/", "--"))
    reranker_ref = reranker_cache / "refs" / "main"
    snapshots = {
        DEFAULT_MODEL_NAME: DEFAULT_MODEL_REVISION if embedding_config.is_file() else None,
        DEFAULT_RERANKER_MODEL_NAME: reranker_ref.read_text().strip() if reranker_ref.is_file() else None,
    }
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=10,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        gpu = f"Unavailable: {error}"
    return {
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "packages": {name: version(name) for name in packages},
        "local_hf_refs": snapshots, "gpu": gpu,
    }


def freeze_top3(questions: list[tuple[str, str]], retriever) -> list[dict]:
    """This boundary receives IDs/questions, never gold pages or answers."""
    records = []
    for case_id, question in questions:
        started = perf_counter()
        sources = retriever.search(question, top_k=3)
        if len(sources) != 3:
            raise ValueError(f"{case_id}: exactly three baseline chunks are required.")
        records.append({
            "case_id": case_id, "question": question,
            "retrieval_seconds": perf_counter() - started,
            "sources": [dict(s, text_sha256=digest(s["text"].encode("utf-8"))) for s in sources],
        })
    return records


def validate_saved(records: list[dict], questions: list[tuple[str, str]], chunks: list[dict]) -> dict:
    ids = [r["case_id"] for r in records]
    if len(set(ids)) != len(ids) or ids != [case_id for case_id, _ in questions]:
        raise ValueError("Saved baseline IDs/order differ from the frozen questions.")
    selected = {}
    for record, (case_id, question) in zip(records, questions):
        sources = record["sources"]
        if record["question"] != question or len(sources) != 3:
            raise ValueError(f"{case_id}: question or Top 3 size changed.")
        for source in sources:
            if source.get("text_sha256") != digest(source["text"].encode("utf-8")):
                raise ValueError(f"{case_id}: saved source hash is invalid.")
        # Shared expansion validates IDs, duplicates and exact source text.
        expand_same_page(sources, chunks)
        selected[case_id] = sources
    return selected


def evidence_inputs(question: str, base: list[dict], chunks: list[dict]) -> dict:
    result = {}
    for variant in VARIANTS:
        started = perf_counter()
        sources = [s.copy() for s in base] if variant == BASE else expand_same_page(base, chunks)
        context = build_context(sources)
        prompt = build_answer_prompt(question, sources)
        result[variant] = {
            "variant": variant, "question": question, "sources": sources,
            "base_chunk_count": len(base), "chunk_count": len(sources),
            "context_words": word_count(sources), "pages": sorted({s["page_number"] for s in sources}),
            "context": context, "context_sha256": digest(context.encode("utf-8")),
            "prompt": prompt, "prompt_sha256": digest(prompt.encode("utf-8")),
            "construction_seconds": perf_counter() - started,
        }
    return result


def request_answer(client, item: dict) -> dict:
    """Only an audited prompt crosses the generation boundary."""
    started = perf_counter()
    record = dict(item)
    record["evidence_check"] = check_percentile_evidence(item["question"], item["sources"])
    record["answer_source"] = "input_size_guard"
    try:
        record["input_size_check"] = validate_prompt_size(item["question"], item["prompt"])
        if record["evidence_check"]["blocked"]:
            record.update(raw_answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                          answer_source="evidence_guard", generation_seconds=perf_counter() - started,
                          prompt_eval_count=None, eval_count=None)
            return record
        record["answer_source"] = "ollama"
        response = client.generate(
            model=DEFAULT_GENERATION_MODEL_NAME, prompt=item["prompt"], think=False, stream=False,
            options={"num_ctx": DEFAULT_CONTEXT_LENGTH, "temperature": DEFAULT_TEMPERATURE},
        )
        record["generation_seconds"] = perf_counter() - started
        for field in RESPONSE_FIELDS:
            record[field] = getattr(response, field, None)
        if not isinstance(response.response, str) or not response.response.strip():
            raise RuntimeError("Ollama returned an empty answer.")
        record["raw_answer"] = response.response
        counts = (record.get("prompt_eval_count"), record.get("eval_count"))
        record["window_audit"] = {
            "input_truncation_verified_absent": False,
            "note": "Reported counts alone cannot prove that the submitted prompt was not truncated.",
            "window_pressure": (
                all(isinstance(n, int) for n in counts) and sum(counts) >= DEFAULT_CONTEXT_LENGTH
            ) or record.get("done_reason") == "length",
        }
    except (OSError, ResponseError, RuntimeError, ValueError, TransportError) as error:
        record["generation_seconds"] = perf_counter() - started
        record["error"] = f"{type(error).__name__}: {error}"
    return record


def run_ab(cases, fixed: dict, chunks: list[dict], client, output: Path, metadata: dict) -> dict:
    """Persist all planned inputs before requests; journal each response."""
    journal = output.with_suffix(".jsonl")
    if output.exists() or journal.exists():
        raise FileExistsError("Output or journal already exists; choose a new run ID.")
    inputs = {case.case_id: evidence_inputs(case.question, fixed[case.case_id], chunks) for case in cases}
    warmups = evidence_inputs("What is the title of this paper?", chunks[:3], chunks)
    report = {
        **metadata, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_status": "running", "repeats": REPEATS,
        "model": DEFAULT_GENERATION_MODEL_NAME, "prompt_variant": "current",
        "evidence_strategy": "reranker", "num_ctx": DEFAULT_CONTEXT_LENGTH,
        "temperature": DEFAULT_TEMPERATURE, "think": False, "stream": False,
        "max_extra_words": 600, "max_context_words": 1200,
        "planned_inputs": inputs, "planned_warmups": warmups, "warmups": [], "results": [],
    }
    write_new(output, report)
    try:
        with journal.open("x", encoding="utf-8", newline="\n") as stream:
            def append(kind, record):
                stream.write(json.dumps({"kind": kind, "record": record}, ensure_ascii=False) + "\n")
                stream.flush()
            append("header", {k: v for k, v in report.items() if k not in ("results", "warmups")})
            for variant in VARIANTS:
                record = request_answer(client, warmups[variant])
                report["warmups"].append(record)
                append("warmup", record)
            if any("error" in record for record in report["warmups"]):
                report["run_status"] = "warmup_failed"
            else:
                for repeat_index in range(REPEATS):
                    for case_index, case in enumerate(cases):
                        for variant in variant_order(case_index, repeat_index):
                            record = request_answer(client, inputs[case.case_id][variant])
                            record.update(case_id=case.case_id, repeat=repeat_index + 1)
                            if "error" not in record:
                                record.update(evaluate_answer(
                                    case, record["raw_answer"], record["sources"], record["generation_seconds"]
                                ))
                            record["passage_coverage"] = passage_coverage(case, record["sources"])
                            report["results"].append(record)
                            append("result", record)
                            status = record.get("error", "OK")
                            print(f"{repeat_index + 1}/{REPEATS} {case.case_id} {variant}: {status}", flush=True)
                report["run_status"] = "complete_with_errors" if any(
                    "error" in r for r in report["results"]
                ) else "complete"
    except BaseException:
        report["run_status"] = "interrupted"
        raise
    finally:
        report["summaries"] = {
            variant: {
                str(repeat): make_summary([r for r in report["results"]
                    if r["variant"] == variant and r["repeat"] == repeat])
                for repeat in range(1, REPEATS + 1)
            } for variant in VARIANTS
        }
        output.write_bytes(json_bytes(report))
    return report


def ollama_runtime(client, host: str) -> dict:
    models = client.list().model_dump(mode="json").get("models", [])
    model = next((m for m in models if m.get("model") == DEFAULT_GENERATION_MODEL_NAME), None)
    if model is None:
        raise ValueError("The required model is not installed locally; no download will be attempted.")
    with urlopen(host.rstrip("/") + "/api/version", timeout=5) as response:
        server_version = json.load(response)
    return {
        "server": server_version, "model": model,
        "show": client.show(DEFAULT_GENERATION_MODEL_NAME).model_dump(mode="json"),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--protocol", type=Path, help="Optional preregistration with frozen file hashes.")
    parser.add_argument("--prepare-only", action="store_true", help="Save Top 3 without calling Ollama.")
    parser.add_argument("--evidence-report", type=Path)
    parser.add_argument("--host", default=DEFAULT_OLLAMA_HOST)
    parser.add_argument("--json-output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.json_output.resolve()
    if output.exists() or (not args.prepare_only and output.with_suffix(".jsonl").exists()):
        raise FileExistsError("Output already exists; choose a new path.")
    if not args.prepare_only and args.evidence_report is None:
        parser.error("--evidence-report is required for generation.")
    freeze = check_freeze(ROOT, args.pdf, args.cases, args.protocol)
    cases = load_evaluation_cases(args.cases)
    questions = [(c.case_id, c.question) for c in cases]
    chunks = chunk_pages(extract_pages(args.pdf))
    runtime = local_runtime()
    if args.prepare_only:
        # Explicit offline loaders prevent the production classes' download fallback.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        from sentence_transformers import CrossEncoder
        from src.hybrid_retriever import HybridRetriever
        from src.reranker import RerankingRetriever
        started = perf_counter()
        semantic = load_embedding_model(local_files_only=True)
        cross_encoder = CrossEncoder(DEFAULT_RERANKER_MODEL_NAME, local_files_only=True)
        hybrid = HybridRetriever(chunks, semantic_model=semantic, exclude_references=False)
        retriever = RerankingRetriever(hybrid, model=cross_encoder)
        indexing_seconds = perf_counter() - started
        records = freeze_top3(questions, retriever)
        validate_saved(records, questions, chunks)
        write_new(output, {
            **freeze, "kind": "fixed_reranker_top3",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "pdf_name": args.pdf.name, "cases_file": args.cases.name,
            "runtime": runtime, "indexing_seconds": indexing_seconds, "records": records,
        })
        print(f"Saved {len(records)} frozen Top 3 sets: {output}", flush=True)
        return
    saved = json.loads(args.evidence_report.read_text(encoding="utf-8"))
    if saved.get("kind") != "fixed_reranker_top3":
        raise ValueError("Expected a fixed Reranker Top 3 report.")
    for key, value in freeze.items():
        if saved.get(key) != value:
            raise ValueError(f"Saved evidence provenance differs: {key}.")
    fixed = validate_saved(saved["records"], questions, chunks)
    client = Client(host=args.host, timeout=300)
    metadata = {
        **freeze, "runtime": runtime, "ollama_runtime": ollama_runtime(client, args.host),
        "pdf_name": args.pdf.name, "cases_file": args.cases.name,
        "evidence_report": args.evidence_report.name,
        "evidence_report_sha256": digest(args.evidence_report.read_bytes()),
        "scoring_note": "References are for post-generation scoring only. Manual semantic review is required.",
    }
    report = run_ab(cases, fixed, chunks, client, output, metadata)
    print(json.dumps({"run_status": report["run_status"], "summaries": report["summaries"]}, indent=2))


if __name__ == "__main__":
    main()
