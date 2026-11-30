"""Offline A/B of fixed Top 3 evidence versus bounded same-page expansion.

The saved retrieval result is never reranked. Extra chunks are chosen only
from pages already present in Top 3, without consulting reference answers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from ollama import Client, ResponseError

from compare_generators import evaluate_answer, make_summary, save_json
from compare_prompt_variants import build_concise_prompt, load_fixed_evidence
from src.chunker import chunk_pages
from src.context_builder import build_context
from src.evaluation_cases import EvaluationCase, load_evaluation_cases
from src.evidence_selector import expand_same_page, word_count
from src.generator import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_GENERATION_MODEL_NAME,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_TEMPERATURE,
)
from src.pdf_reader import extract_pages
from src.retrieval_metrics import evaluate_passage_coverage


BASE = "top3"
EXPANDED = "same_page_expanded"
VARIANTS = (BASE, EXPANDED)


def variant_order(case_index: int, repeat_index: int) -> tuple[str, str]:
    return VARIANTS if (case_index + repeat_index) % 2 == 0 else VARIANTS[::-1]


def passage_coverage(case: EvaluationCase, sources: list[dict[str, Any]]) -> dict[str, Any] | None:
    if case.should_refuse or not case.evidence_groups:
        return None
    if any(not group.passage_signatures for group in case.evidence_groups):
        return None
    return evaluate_passage_coverage(sources, case.evidence_groups, k=len(sources))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--evidence-report", type=Path, required=True)
    parser.add_argument("--evidence-strategy", default="diversity")
    parser.add_argument("--model", default=DEFAULT_GENERATION_MODEL_NAME)
    parser.add_argument("--host", default=DEFAULT_OLLAMA_HOST)
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_CONTEXT_LENGTH)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-extra-words", type=int, default=600)
    parser.add_argument("--max-context-words", type=int, default=1200)
    parser.add_argument("--evidence-only", action="store_true", help="Inspect expansion and passage coverage without calling Ollama or writing a report.")
    parser.add_argument("--json-output", type=Path, help="Required unless --evidence-only is set.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repeats < 1 or args.num_ctx < 1 or args.temperature < 0:
        raise ValueError("Repeats and context length must be positive; temperature must be nonnegative.")
    if not args.evidence_only and args.json_output is None:
        raise ValueError("--json-output is required for a generation A/B run.")
    output = args.json_output.expanduser().resolve() if args.json_output else None
    if output is not None and output.exists() and not args.evidence_only:
        raise FileExistsError(f"Output already exists: {output}")
    pdf = args.pdf.expanduser().resolve()
    if not pdf.is_file() or pdf.suffix.lower() != ".pdf":
        raise FileNotFoundError(f"PDF not found: {pdf}")
    cases = load_evaluation_cases(args.cases)
    cases_payload = json.loads(args.cases.read_text(encoding="utf-8"))
    declared_pdf_hash = cases_payload.get("source", {}).get("pdf_sha256")
    if declared_pdf_hash and hashlib.sha256(pdf.read_bytes()).hexdigest() != declared_pdf_hash.lower():
        raise ValueError("PDF SHA256 does not match the case file's pinned source.")
    payload = json.loads(args.evidence_report.read_text(encoding="utf-8"))
    if payload.get("pdf_name") != pdf.name or payload.get("cases_file") != args.cases.name or payload.get("top_k") != 3:
        raise ValueError("Saved evidence report does not match the selected PDF and cases.")
    model_runs = [run for run in payload.get("models", []) if run.get("model") == args.model and run.get("evidence_strategy") == args.evidence_strategy]
    if len(model_runs) != 1:
        raise ValueError("Expected exactly one matching model/evidence run.")
    fixed = load_fixed_evidence(args.evidence_report, cases, args.evidence_strategy)
    if any(len(sources) != 3 for sources in fixed.values()):
        raise ValueError("Every saved baseline must contain exactly three chunks.")
    all_chunks = chunk_pages(extract_pages(pdf))
    evidence = {
        case.case_id: {
            BASE: fixed[case.case_id],
            EXPANDED: expand_same_page(
                fixed[case.case_id], all_chunks,
                max_extra_words=args.max_extra_words,
                max_context_words=args.max_context_words,
            ),
        }
        for case in cases
    }

    if args.evidence_only:
        inspection = []
        for case in cases:
            base = evidence[case.case_id][BASE]
            expanded = evidence[case.case_id][EXPANDED]
            base_coverage = passage_coverage(case, base)
            expanded_coverage = passage_coverage(case, expanded)
            inspection.append({
                "case_id": case.case_id,
                "base_words": word_count(base),
                "expanded_words": word_count(expanded),
                "added_chunks": [
                    {"page_number": chunk["page_number"], "chunk_index": chunk["chunk_index"]}
                    for chunk in expanded[len(base):]
                ],
                "base_passage_claims": None if base_coverage is None else base_coverage["passage_covered_claims"],
                "expanded_passage_claims": None if expanded_coverage is None else expanded_coverage["passage_covered_claims"],
            })
        print(json.dumps(inspection, indent=2, ensure_ascii=False))
        return

    client = Client(host=args.host)
    records: list[dict[str, Any]] = []
    print(f"Comparing {len(cases)} cases x {args.repeats} repeats x 2 evidence variants.", flush=True)
    for repeat_index in range(args.repeats):
        for case_index, case in enumerate(cases):
            for variant in variant_order(case_index, repeat_index):
                sources = evidence[case.case_id][variant]
                context = build_context(sources)
                prompt = build_concise_prompt(case.question, sources)
                started = perf_counter()
                try:
                    response = client.generate(
                        model=args.model, prompt=prompt, think=False, stream=False,
                        options={"num_ctx": args.num_ctx, "temperature": args.temperature},
                    )
                    answer = response.response
                    if not isinstance(answer, str) or not answer.strip():
                        raise RuntimeError("Ollama returned an empty answer.")
                    record = evaluate_answer(case, answer.strip(), sources, perf_counter() - started)
                    record["prompt_eval_count"] = response.prompt_eval_count
                    record["eval_count"] = response.eval_count
                except (ConnectionError, ResponseError, RuntimeError, ValueError) as error:
                    record = {
                        "case_id": case.case_id,
                        "question": case.question,
                        "generation_seconds": perf_counter() - started,
                        "error": f"{type(error).__name__}: {error}",
                    }
                record.update({
                    "repeat": repeat_index + 1,
                    "variant": variant,
                    "base_chunk_count": len(evidence[case.case_id][BASE]),
                    "chunk_count": len(sources),
                    "context_words": word_count(sources),
                    "added_chunks": [
                        {"page_number": source["page_number"], "chunk_index": source["chunk_index"]}
                        for source in sources[len(evidence[case.case_id][BASE]):]
                    ],
                    "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    "passage_coverage": passage_coverage(case, sources),
                })
                records.append(record)
                print(f"{repeat_index + 1}/{args.repeats} {case.case_id} {variant}: {'ERROR' if 'error' in record else 'OK'}", flush=True)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pdf_name": pdf.name,
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "cases_file": args.cases.name,
        "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "evidence_report": args.evidence_report.name,
        "evidence_report_sha256": hashlib.sha256(args.evidence_report.read_bytes()).hexdigest(),
        "model": args.model,
        "evidence_strategy": args.evidence_strategy,
        "prompt_variant": "concise",
        "num_ctx": args.num_ctx,
        "temperature": args.temperature,
        "repeats": args.repeats,
        "max_extra_words": args.max_extra_words,
        "max_context_words": args.max_context_words,
        "expansion_rule": "Keep saved Top 3 in order; append unselected chunks only from their pages, by base page rank then chunk index, while whole chunks fit both word caps; no reference-answer lookup.",
        "results": records,
        "summaries": {variant: make_summary([r for r in records if r["variant"] == variant]) for variant in VARIANTS},
    }
    assert output is not None
    save_json(output, report, overwrite=False)
    print(json.dumps(report["summaries"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
