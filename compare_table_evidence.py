"""Offline A/B of fixed Top 3 versus bounded table-caption evidence.

Only an explicit ``Table N`` in the question activates expansion. The rule
searches pages already present in the saved Top 3, never reference answers or
gold evidence pages. It keeps the Top 3 intact and appends whole PDF chunks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from ollama import ResponseError

from compare_generators import evaluate_answer, make_summary, save_json
from src.chunker import chunk_pages
from src.context_builder import build_context
from src.evaluation_cases import EvaluationCase, load_evaluation_cases
from src.generator import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_GENERATION_MODEL_NAME,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_TEMPERATURE,
    OllamaGenerator,
)
from src.pdf_reader import extract_pages
from src.prompt_builder import build_answer_prompt
from src.retrieval_metrics import evaluate_passage_coverage


BASE = "top3"
EXPANDED = "table_caption_expanded"
VARIANTS = (BASE, EXPANDED)
TABLE_QUERY_PATTERN = re.compile(r"\bTable\s+(\d+)\b", re.IGNORECASE)


def word_count(sources: list[dict[str, Any]]) -> int:
    return sum(len(source["text"].split()) for source in sources)


def variant_order(case_index: int, repeat_index: int) -> tuple[str, str]:
    return VARIANTS if (case_index + repeat_index) % 2 == 0 else VARIANTS[::-1]


def expand_table_caption(
    base: list[dict[str, Any]],
    all_chunks: list[dict[str, Any]],
    question: str,
    *,
    max_extra_words: int = 400,
    max_context_words: int = 1200,
) -> list[dict[str, Any]]:
    """Append caption and neighboring chunks from already selected PDF pages.

    Caption chunks are preferred, then the following and preceding chunks.
    Whole chunks are accepted only while both word limits are respected.
    """
    if not base:
        raise ValueError("Base evidence cannot be empty.")
    if isinstance(max_extra_words, bool) or not isinstance(max_extra_words, int) or max_extra_words < 0:
        raise ValueError("max_extra_words must be a nonnegative integer.")
    if isinstance(max_context_words, bool) or not isinstance(max_context_words, int) or max_context_words < 1:
        raise ValueError("max_context_words must be a positive integer.")
    build_context(base)
    base_words = word_count(base)
    if base_words > max_context_words:
        raise ValueError("Base evidence exceeds max_context_words; refusing to truncate it.")

    lookup = {(chunk["page_number"], chunk["chunk_index"]): chunk for chunk in all_chunks}
    if len(lookup) != len(all_chunks):
        raise ValueError("PDF chunks have duplicate page/chunk keys.")
    selected: set[tuple[int, int]] = set()
    page_order: list[int] = []
    for source in base:
        key = (source["page_number"], source["chunk_index"])
        if key in selected:
            raise ValueError(f"Duplicate base chunk: {key}.")
        if key not in lookup or source["text"] != lookup[key]["text"]:
            raise ValueError(f"Saved evidence does not match PDF chunk: {key}.")
        selected.add(key)
        if source["page_number"] not in page_order:
            page_order.append(source["page_number"])

    result = [source.copy() for source in base]
    table_match = TABLE_QUERY_PATTERN.search(question)
    if table_match is None or max_extra_words == 0:
        return result

    caption_pattern = re.compile(
        rf"\bTable\s+{re.escape(table_match.group(1))}\s*:",
        re.IGNORECASE,
    )
    page_chunks: dict[int, dict[int, dict[str, Any]]] = {}
    for chunk in all_chunks:
        page_chunks.setdefault(chunk["page_number"], {})[chunk["chunk_index"]] = chunk

    extra_words = 0
    for page in page_order:
        chunks = page_chunks[page]
        captions = sorted(
            index for index, chunk in chunks.items()
            if caption_pattern.search(chunk["text"])
        )
        for caption_index in captions:
            for index in (caption_index, caption_index + 1, caption_index - 1):
                key = (page, index)
                chunk = chunks.get(index)
                if chunk is None or key in selected:
                    continue
                count = len(chunk["text"].split())
                if (
                    count > 0
                    and extra_words + count <= max_extra_words
                    and base_words + extra_words + count <= max_context_words
                ):
                    result.append(chunk.copy())
                    selected.add(key)
                    extra_words += count
    return result


def passage_coverage(
    case: EvaluationCase,
    sources: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if case.should_refuse or not case.evidence_groups:
        return None
    if any(not group.passage_signatures for group in case.evidence_groups):
        return None
    return evaluate_passage_coverage(sources, case.evidence_groups, k=len(sources))


def load_model_evidence(
    payload: dict[str, Any],
    cases: list[EvaluationCase],
    model: str,
    strategy: str,
) -> dict[str, list[dict[str, Any]]]:
    """Select one saved model/strategy run and verify its case alignment."""
    runs = [
        run for run in payload.get("models", [])
        if run.get("model") == model and run.get("evidence_strategy") == strategy
    ]
    if len(runs) != 1:
        raise ValueError("Expected exactly one matching model/evidence run.")
    records = runs[0].get("results", [])
    by_id = {record["case_id"]: record for record in records}
    if len(by_id) != len(records) or set(by_id) != {case.case_id for case in cases}:
        raise ValueError("Evidence report cases must match the case file exactly.")
    fixed: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        record = by_id[case.case_id]
        if record.get("question") != case.question:
            raise ValueError(f"Question mismatch for {case.case_id}.")
        sources = record.get("retrieved_sources")
        if not isinstance(sources, list) or len(sources) != 3:
            raise ValueError(f"Expected exactly three saved chunks for {case.case_id}.")
        build_context(sources)
        fixed[case.case_id] = sources
    return fixed


def load_experiment_evidence(
    pdf: Path,
    cases_path: Path,
    evidence_report: Path,
    model: str,
    strategy: str,
    max_extra_words: int,
    max_context_words: int,
) -> tuple[list[EvaluationCase], dict[str, dict[str, list[dict[str, Any]]]]]:
    cases_payload = json.loads(cases_path.read_text(encoding="utf-8"))
    declared_hash = cases_payload.get("source", {}).get("pdf_sha256")
    if declared_hash and hashlib.sha256(pdf.read_bytes()).hexdigest() != declared_hash.lower():
        raise ValueError("PDF SHA256 does not match the case file's pinned source.")

    payload = json.loads(evidence_report.read_text(encoding="utf-8"))
    if (
        payload.get("pdf_name") != pdf.name
        or payload.get("cases_file") != cases_path.name
        or payload.get("top_k") != 3
    ):
        raise ValueError("Saved evidence report does not match the selected PDF and cases.")
    cases = load_evaluation_cases(cases_path)
    fixed = load_model_evidence(payload, cases, model, strategy)
    all_chunks = chunk_pages(extract_pages(pdf))
    evidence = {
        case.case_id: {
            BASE: fixed[case.case_id],
            EXPANDED: expand_table_caption(
                fixed[case.case_id],
                all_chunks,
                case.question,
                max_extra_words=max_extra_words,
                max_context_words=max_context_words,
            ),
        }
        for case in cases
    }
    return cases, evidence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--evidence-report", type=Path, required=True)
    parser.add_argument("--evidence-strategy", default="reranker")
    parser.add_argument("--model", default=DEFAULT_GENERATION_MODEL_NAME)
    parser.add_argument("--host", default=DEFAULT_OLLAMA_HOST)
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_CONTEXT_LENGTH)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-extra-words", type=int, default=400)
    parser.add_argument("--max-context-words", type=int, default=1200)
    parser.add_argument(
        "--evidence-only", action="store_true",
        help="Inspect evidence coverage without Ollama or an output file.",
    )
    parser.add_argument("--json-output", type=Path)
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
    cases_path = args.cases.expanduser().resolve()
    evidence_report = args.evidence_report.expanduser().resolve()
    if not pdf.is_file() or pdf.suffix.lower() != ".pdf":
        raise FileNotFoundError(f"PDF not found: {pdf}")

    cases, evidence = load_experiment_evidence(
        pdf, cases_path, evidence_report, args.model, args.evidence_strategy,
        args.max_extra_words, args.max_context_words,
    )
    if args.evidence_only:
        for case in cases:
            base = evidence[case.case_id][BASE]
            expanded = evidence[case.case_id][EXPANDED]
            before = passage_coverage(case, base)
            after = passage_coverage(case, expanded)
            print(json.dumps({
                "case_id": case.case_id,
                "base_words": word_count(base),
                "expanded_words": word_count(expanded),
                "added_chunks": [
                    {"page_number": chunk["page_number"], "chunk_index": chunk["chunk_index"]}
                    for chunk in expanded[len(base):]
                ],
                "base_passage_covered": None if before is None else before["full_passage_coverage"],
                "expanded_passage_covered": None if after is None else after["full_passage_coverage"],
            }, ensure_ascii=False))
        return

    generator = OllamaGenerator(
        model=args.model, host=args.host,
        num_ctx=args.num_ctx, temperature=args.temperature,
    )
    records: list[dict[str, Any]] = []
    print(f"Comparing {len(cases)} cases x {args.repeats} repeats x 2 evidence variants.", flush=True)
    for repeat_index in range(args.repeats):
        for case_index, case in enumerate(cases):
            base = evidence[case.case_id][BASE]
            for variant in variant_order(case_index, repeat_index):
                sources = evidence[case.case_id][variant]
                prompt = build_answer_prompt(case.question, sources)
                started = perf_counter()
                try:
                    answer = generator.generate(case.question, sources)
                    record = evaluate_answer(case, answer, sources, perf_counter() - started)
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
                    "context_words": word_count(sources),
                    "added_chunks": [
                        {"page_number": source["page_number"], "chunk_index": source["chunk_index"]}
                        for source in sources[len(base):]
                    ],
                    "context_sha256": hashlib.sha256(build_context(sources).encode("utf-8")).hexdigest(),
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    "passage_coverage": passage_coverage(case, sources),
                })
                records.append(record)
                status = "ERROR" if "error" in record else "OK"
                print(f"{repeat_index + 1}/{args.repeats} {case.case_id} {variant}: {status}", flush=True)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pdf_name": pdf.name,
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "cases_file": cases_path.name,
        "cases_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(),
        "evidence_report": evidence_report.name,
        "evidence_report_sha256": hashlib.sha256(evidence_report.read_bytes()).hexdigest(),
        "model": args.model,
        "evidence_strategy": args.evidence_strategy,
        "prompt_variant": "current",
        "num_ctx": args.num_ctx,
        "temperature": args.temperature,
        "repeats": args.repeats,
        "max_extra_words": args.max_extra_words,
        "max_context_words": args.max_context_words,
        "expansion_rule": (
            "Keep saved Top 3 in order; for an explicit Table N question, search "
            "only those pages for a Table N: caption, then append its chunk "
            "and following/preceding chunks within both word caps. Never use gold answers or pages."
        ),
        "results": records,
        "summaries": {
            variant: make_summary([record for record in records if record["variant"] == variant])
            for variant in VARIANTS
        },
    }
    assert output is not None
    save_json(output, report, overwrite=False)
    print(json.dumps(report["summaries"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
