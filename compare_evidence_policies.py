"""Compare three evidence policies on fixed, document-specific questions.

Preparation is offline. Generation reuses frozen inputs and never selects
evidence using reference annotations. No service startup or model download.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import permutations
import json
import os
from pathlib import Path
from time import perf_counter

from ollama import Client
from compare_generators import evaluate_answer, make_summary
from compare_cross_document_evidence import digest, json_bytes, local_runtime, ollama_runtime, request_answer, write_new
from compare_same_page_expansion import passage_coverage
from src.chunker import chunk_pages
from src.context_builder import build_context
from src.evaluation_cases import EvaluationCase, EvidenceGroup, load_evaluation_cases
from src.evidence_selector import expand_same_page, expand_relevant_same_page, word_count
from src.generator import DEFAULT_GENERATION_MODEL_NAME
from src.pdf_reader import extract_pages
from src.prompt_builder import build_answer_prompt

ROOT = Path(__file__).resolve().parent
MODES = ("top3", "page_order", "query_ranked")
ORDERS = tuple(permutations(MODES))


def mode_order(case_index: int, repeat_index: int, modes=MODES) -> tuple[str, ...]:
    if len(modes) != 3 or len(set(modes)) != 3:
        raise ValueError("Exactly three distinct modes are required.")
    orders = tuple(permutations(modes))
    return orders[(case_index + 3 * repeat_index) % len(orders)]


def model_input(question: str, sources: list[dict], mode: str, construction_seconds=0.0) -> dict:
    context = build_context(sources)
    prompt = build_answer_prompt(question, sources)
    return {
        "variant": mode, "question": question, "sources": sources,
        "chunk_count": len(sources), "context_words": word_count(sources),
        "pages": sorted({s["page_number"] for s in sources}),
        "context": context, "context_sha256": digest(context.encode("utf-8")),
        "prompt": prompt, "prompt_sha256": digest(prompt.encode("utf-8")),
        "construction_seconds": construction_seconds,
    }


def fingerprints() -> dict:
    paths = [ROOT / "main.py", ROOT / "requirements.txt", *sorted((ROOT / "src").glob("*.py"))]
    paths += [Path(__file__), ROOT / "compare_cross_document_evidence.py",
              ROOT / "compare_same_page_expansion.py", ROOT / "compare_generators.py"]
    adjacent_runner = ROOT / "compare_adjacent_evidence.py"
    if adjacent_runner.is_file():
        paths.append(adjacent_runner)
    return {p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in paths}


def prepare(spec_path: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    from sentence_transformers import CrossEncoder
    from src.hybrid_retriever import HybridRetriever
    from src.retriever import load_embedding_model
    from src.reranker import RerankingRetriever, DEFAULT_RERANKER_MODEL_NAME
    frozen = fingerprints()
    embedding = load_embedding_model(local_files_only=True)
    cross = CrossEncoder(DEFAULT_RERANKER_MODEL_NAME, local_files_only=True)
    records, warmups, sources = [], [], {}
    for paper in spec["papers"]:
        pdf, case_path = ROOT / paper["pdf"], ROOT / paper["cases"]
        cases = load_evaluation_cases(case_path)
        declared = json.loads(case_path.read_text(encoding="utf-8"))["source"]["pdf_sha256"]
        if digest(pdf.read_bytes()) != declared.lower():
            raise ValueError("PDF differs from pinned case source.")
        sources[paper["pdf"]] = digest(pdf.read_bytes())
        sources[paper["cases"]] = digest(case_path.read_bytes())
        chunks = chunk_pages(extract_pages(pdf))
        hybrid = HybridRetriever(chunks, semantic_model=embedding, exclude_references=False)
        ranker = RerankingRetriever(hybrid, model=cross)
        warmups.append(model_input("What is the title of this paper?", chunks[:3], "warmup"))
        for case in cases:
            started = perf_counter()
            base = ranker.search(case.question, top_k=3)
            retrieval_seconds = perf_counter() - started
            if len(base) != 3:
                raise ValueError("Exactly three baseline chunks are required.")
            variants = {"top3": model_input(case.question, base, "top3")}
            for mode, expand in (
                ("page_order", lambda: expand_same_page(base, chunks)),
                ("query_ranked", lambda: expand_relevant_same_page(case.question, base, chunks, ranker)),
            ):
                started = perf_counter()
                expanded = expand()
                variants[mode] = model_input(case.question, expanded, mode, perf_counter() - started)
                if expanded[:3] != base or word_count(expanded) > 1200:
                    raise ValueError("Evidence prefix or word cap was violated.")
            # Scoring annotations are attached only after selection is complete.
            records.append({
                "paper": paper["paper_id"], "case": asdict(case),
                "retrieval_seconds": retrieval_seconds, "inputs": variants,
                "coverage": {mode: passage_coverage(case, item["sources"]) for mode, item in variants.items()},
            })
            print(f"Prepared {paper['paper_id']} {case.case_id}", flush=True)
    if fingerprints() != frozen:
        raise ValueError("Code changed during preparation.")
    write_new(output, {
        "kind": "frozen_three_policy_inputs", "code_sha256": frozen,
        "source_sha256": sources, "spec_sha256": digest(spec_path.read_bytes()),
        "runtime": local_runtime(), "records": records, "warmups": warmups,
        "limits": "Original 3 chunks retained; 600 extra / 1200 total words. Gold used only for post-selection scoring.",
    })


def load_case(data: dict) -> EvaluationCase:
    return EvaluationCase(**{**data, "evidence_groups": [
        EvidenceGroup(**g) for g in data.get("evidence_groups", [])
    ]})


def generate(inputs_path: Path, output: Path) -> None:
    journal = output.with_suffix(".jsonl")
    if output.exists() or journal.exists():
        raise FileExistsError("Choose a new output/journal path.")
    data = json.loads(inputs_path.read_text(encoding="utf-8"))
    if data["code_sha256"] != fingerprints():
        raise ValueError("Code changed after input freeze.")
    for name, expected in data["source_sha256"].items():
        if digest((ROOT / name).read_bytes()) != expected:
            raise ValueError(f"Input source changed: {name}")
    modes = tuple(data.get("modes", MODES))
    mode_order(0, 0, modes)
    if any(set(row["inputs"]) != set(modes) for row in data["records"]):
        raise ValueError("Frozen mode declarations and inputs differ.")
    client = Client(timeout=300)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "run_status": "running",
        "inputs_file": inputs_path.name, "inputs_sha256": digest(inputs_path.read_bytes()),
        "code_sha256": data["code_sha256"], "source_sha256": data["source_sha256"],
        "ollama": ollama_runtime(client, "http://127.0.0.1:11434"),
        "model": DEFAULT_GENERATION_MODEL_NAME, "num_ctx": 4096, "temperature": 0,
        "think": False, "repeats": 2, "modes": list(modes),
        "warmups": [], "results": [],
        "review_note": "Self-authored cases. Existing failures informed development; this is not independent blind validation.",
    }
    write_new(output, report)
    try:
        with journal.open("x", encoding="utf-8", newline="\n") as stream:
            def append(kind, record):
                stream.write(json.dumps({"kind": kind, "record": record}, ensure_ascii=False) + "\n")
                stream.flush()
            append("header", report.copy())
            for item in data["warmups"]:
                result = request_answer(client, item)
                report["warmups"].append(result)
                append("warmup", result)
            if any("error" in r for r in report["warmups"]):
                report["run_status"] = "warmup_failed"
            else:
                for repeat in range(2):
                    for index, row in enumerate(data["records"]):
                        case = load_case(row["case"])
                        for mode in mode_order(index, repeat, modes):
                            result = request_answer(client, row["inputs"][mode])
                            result.update(paper=row["paper"], case_id=case.case_id, repeat=repeat + 1)
                            if "error" not in result:
                                result.update(evaluate_answer(case, result["raw_answer"], result["sources"], result["generation_seconds"]))
                            result["passage_coverage"] = row["coverage"][mode]
                            report["results"].append(result)
                            append("result", result)
                            print(f"{repeat+1}/2 {row['paper']} {case.case_id} {mode}: {result.get('error', 'OK')}", flush=True)
                report["run_status"] = "complete_with_errors" if any("error" in r for r in report["results"]) else "complete"
    except BaseException:
        report["run_status"] = "interrupted"
        raise
    finally:
        report["summaries"] = {
            paper: {mode: make_summary([r for r in report["results"] if r["paper"] == paper and r["variant"] == mode])
                    for mode in modes}
            for paper in sorted({r["paper"] for r in report["results"]})
        }
        output.write_bytes(json_bytes(report))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", type=Path, help="Specification naming pinned PDFs and case files.")
    group.add_argument("--generate", type=Path, help="Frozen prepared inputs; no retrieval is rerun.")
    parser.add_argument("--json-output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.prepare:
        prepare(args.prepare, args.json_output)
    else:
        generate(args.generate, args.json_output)


if __name__ == "__main__":
    main()
