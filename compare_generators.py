"""Compare local answer models on one fixed retrieval pipeline.

The PDF and document-specific evaluation cases are supplied explicitly.
Citation accuracy and content correctness remain human-review fields:
page-number matching alone cannot establish that a citation supports the
claim next to it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from ollama import ResponseError

from src.answer_checks import citation_format_details, extract_cited_pages, has_refusal_after_text
from src.chunker import chunk_pages
from src.evidence_selector import select_diverse_evidence
from src.evaluation_cases import (
    EvaluationCase,
    load_evaluation_cases,
    select_cases,
)
from src.generator import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_GENERATION_MODEL_NAME,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_TEMPERATURE,
    OllamaGenerator,
)
from src.hybrid_retriever import HybridRetriever
from src.pdf_reader import extract_pages
from src.prompt_builder import INSUFFICIENT_EVIDENCE_MESSAGE
from src.reranker import RerankingRetriever


ANSWER_TOP_K = 3
DIVERSITY_CANDIDATE_K = 10
RERANKER_STRATEGY = "reranker"
DIVERSITY_STRATEGY = "diversity"
EVIDENCE_STRATEGIES = (RERANKER_STRATEGY, DIVERSITY_STRATEGY)
EVIDENCE_STRATEGY_LABELS = {
    RERANKER_STRATEGY: "Hybrid + Reranker",
    DIVERSITY_STRATEGY: "Hybrid + Reranker + Diversity",
}
THINK_OPEN_TAG = "<think>"
THINK_CLOSE_TAG = "</think>"


def console_safe_text(value: object) -> str:
    """Replace characters unsupported by the Windows parent console."""
    text = str(value)
    if sys.platform != "win32":
        return text
    try:
        return text.encode("mbcs", errors="replace").decode("mbcs")
    except LookupError:
        return text.encode("ascii", errors="replace").decode("ascii")


def console_print(*values: object, sep: str = " ", end: str = "\n") -> None:
    print(*(console_safe_text(value) for value in values), sep=sep, end=end)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Ollama models with the same Hybrid + Reranker Top 3 evidence."
        )
    )
    parser.add_argument(
        "--pdf",
        required=True,
        type=Path,
        help="Path to the research paper PDF.",
    )
    parser.add_argument(
        "--cases",
        required=True,
        type=Path,
        help="Path to a JSON file containing evaluation cases.",
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help=(
            "Ollama model to evaluate. Repeat for multiple models. "
            f"Default: {DEFAULT_GENERATION_MODEL_NAME}."
        ),
    )
    parser.add_argument("--host", default=DEFAULT_OLLAMA_HOST)
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_CONTEXT_LENGTH)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-k", type=int, default=ANSWER_TOP_K)
    parser.add_argument(
        "--evidence-strategy",
        action="append",
        dest="evidence_strategies",
        choices=EVIDENCE_STRATEGIES,
        help=(
            "Evidence selection strategy. Repeat to run an A/B comparison. "
            f"Choices: {', '.join(EVIDENCE_STRATEGIES)}. "
            f"Default: {RERANKER_STRATEGY}."
        ),
    )
    parser.add_argument(
        "--include-refusal-case",
        action="store_true",
        help="Also evaluate cases marked with should_refuse=true.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Optionally save the complete machine-readable evaluation record.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow an existing --json-output file to be replaced.",
    )
    return parser.parse_args()


def ordered_unique(values: list[int]) -> list[int]:
    return list(dict.fromkeys(values))


def build_evidence_sets(
    reranked_candidates: list[dict[str, Any]],
    top_k: int,
    strategies: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """Build comparable Top K evidence sets from one reranked candidate list."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    unknown = [strategy for strategy in strategies if strategy not in EVIDENCE_STRATEGIES]
    if unknown:
        raise ValueError(f"Unknown evidence strategy: {unknown[0]}")

    evidence_sets: dict[str, list[dict[str, Any]]] = {}
    for strategy in dict.fromkeys(strategies):
        if strategy == RERANKER_STRATEGY:
            evidence_sets[strategy] = [
                result.copy() for result in reranked_candidates[:top_k]
            ]
        else:
            evidence_sets[strategy] = select_diverse_evidence(
                reranked_candidates,
                top_k=top_k,
            )
    return evidence_sets


def extract_final_answer(answer: str) -> tuple[str, bool]:
    """Separate a model's visible answer from any leaked thinking block."""
    stripped = answer.strip()
    lowered = stripped.lower()
    thinking_detected = THINK_OPEN_TAG in lowered
    close_index = lowered.rfind(THINK_CLOSE_TAG)

    if thinking_detected and close_index >= 0:
        final_start = close_index + len(THINK_CLOSE_TAG)
        return stripped[final_start:].strip(), True

    # Keep malformed output intact so evaluation never silently loses text.
    return stripped, thinking_detected


def source_record(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "page_number": result["page_number"],
        "chunk_index": result["chunk_index"],
        "rerank_score": result.get("rerank_score"),
        "rrf_score": result.get("rrf_score"),
        "text": result["text"],
    }


def evaluate_answer(
    case: EvaluationCase,
    answer: str,
    results: list[dict[str, Any]],
    generation_seconds: float,
) -> dict[str, Any]:
    final_answer, thinking_detected = extract_final_answer(answer)
    retrieved_pages = ordered_unique(
        [int(result["page_number"]) for result in results]
    )
    cited_pages = extract_cited_pages(final_answer)
    citation_format_compliant, invalid_citation_formats = (
        citation_format_details(final_answer)
    )
    outside_retrieval = [
        page for page in cited_pages if page not in retrieved_pages
    ]
    is_refusal = final_answer == INSUFFICIENT_EVIDENCE_MESSAGE
    exact_refusal = is_refusal if case.should_refuse else False
    refusal_after_text = has_refusal_after_text(final_answer)
    refusal_correct = is_refusal == case.should_refuse and not refusal_after_text

    return {
        "case_id": case.case_id,
        "question": case.question,
        "should_refuse": case.should_refuse,
        "expected_answer": case.expected_answer,
        "reference_supporting_pages": case.supporting_pages,
        "retrieved_pages": retrieved_pages,
        "retrieved_sources": [source_record(result) for result in results],
        "raw_answer": answer,
        "answer": final_answer,
        "thinking_detected": thinking_detected,
        "cited_pages": cited_pages,
        "citations_outside_retrieval": outside_retrieval,
        "has_page_citation": bool(cited_pages),
        "citation_format_compliant": citation_format_compliant,
        "invalid_citation_formats": invalid_citation_formats,
        "is_refusal": is_refusal,
        "exact_refusal": exact_refusal,
        "refusal_after_text": refusal_after_text,
        "refusal_correct": refusal_correct,
        "generation_seconds": generation_seconds,
        "manual_review": {
            "citation_accuracy_0_to_2": None,
            "content_correctness_0_to_2": None,
            "notes": "",
        },
    }


def print_case(record: dict[str, Any]) -> None:
    console_print("\n" + "-" * 80)
    console_print(f"{record['case_id']}: {record['question']}")
    console_print(f"Retrieved pages: {record['retrieved_pages']}")
    console_print(f"Reference pages: {record['reference_supporting_pages']}")
    console_print(f"Reference answer: {record['expected_answer']}")
    console_print("Answer:")
    console_print(record["answer"])
    console_print(
        "Thinking output detected: "
        f"{'YES' if record['thinking_detected'] else 'NO'}"
    )
    console_print(f"Cited pages: {record['cited_pages']}")
    console_print(
        "Citation format: "
        f"{'PASS' if record['citation_format_compliant'] else 'FAIL'}"
    )
    if record["invalid_citation_formats"]:
        console_print(
            "Invalid citation forms: "
            f"{record['invalid_citation_formats']}"
        )
    console_print(
        "Citations outside retrieved Top K: "
        f"{record['citations_outside_retrieval']}"
    )
    console_print(
        "Refusal behavior: "
        f"{'PASS' if record['refusal_correct'] else 'FAIL'}"
    )
    console_print(f"Generation time: {record['generation_seconds']:.3f} s")
    console_print("Citation accuracy (0-2): REVIEW REQUIRED")
    console_print("Content correctness (0-2): REVIEW REQUIRED")


def make_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [record for record in records if "error" not in record]
    model_answers = [record for record in successful
                     if record.get("answer_source", "ollama") != "evidence_guard"]
    times = [record["generation_seconds"] for record in model_answers]
    return {
        "completed_cases": len(successful),
        "model_answers_completed": len(model_answers),
        "guard_responses": len(successful) - len(model_answers),
        "generation_timing_scope": "Model answers only; marked evidence-guard responses excluded.",
        "failed_cases": len(records) - len(successful),
        "refusal_behavior_passes": sum(
            bool(record.get("refusal_correct")) for record in successful
        ),
        "unexpected_refusals": sum(
            bool(record.get("is_refusal"))
            and not bool(record.get("should_refuse"))
            for record in successful
        ),
        "refusals_after_text": sum(bool(record.get("refusal_after_text")) for record in successful),
        "required_refusals_passed": sum(
            bool(record.get("is_refusal"))
            and bool(record.get("should_refuse"))
            for record in successful
        ),
        "answers_with_thinking": sum(
            bool(record.get("thinking_detected")) for record in successful
        ),
        "answers_with_page_citations": sum(
            bool(record.get("has_page_citation")) for record in successful
        ),
        "citation_format_compliant_answers": sum(
            bool(record.get("citation_format_compliant"))
            for record in successful
            if not bool(record.get("should_refuse"))
        ),
        "answers_citing_outside_retrieval": sum(
            bool(record.get("citations_outside_retrieval"))
            for record in successful
        ),
        "total_generation_seconds": sum(times),
        "mean_generation_seconds": statistics.fmean(times) if times else None,
        "median_generation_seconds": statistics.median(times) if times else None,
    }


def save_json(path: Path, payload: dict[str, Any], overwrite: bool) -> None:
    output_path = path.expanduser().resolve()
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Use --overwrite to replace it."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    console_print(f"\nSaved JSON report: {output_path}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    args = parse_args()
    models = args.models or [DEFAULT_GENERATION_MODEL_NAME]
    evidence_strategies = list(
        dict.fromkeys(args.evidence_strategies or [RERANKER_STRATEGY])
    )
    pdf_path = args.pdf.expanduser().resolve()
    cases_path = args.cases.expanduser().resolve()
    cases = select_cases(
        load_evaluation_cases(cases_path),
        include_refusal_cases=args.include_refusal_case,
    )

    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1.")
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Input file must be a PDF: {pdf_path}")

    console_print("Building one shared Hybrid + Reranker index...")
    pages = extract_pages(pdf_path)
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError(
            "No extractable text was found. The PDF may require OCR."
        )
    hybrid = HybridRetriever(chunks, exclude_references=False)
    reranker = RerankingRetriever(hybrid)

    candidate_k = max(args.top_k, DIVERSITY_CANDIDATE_K)
    console_print(
        f"Precomputing one shared reranked candidate pool (Top {candidate_k}) "
        f"for {len(cases)} evaluation cases..."
    )
    evidence_by_case = {}
    for case in cases:
        candidates = reranker.search(case.question, top_k=candidate_k)
        evidence_by_case[case.case_id] = build_evidence_sets(
            candidates,
            top_k=args.top_k,
            strategies=evidence_strategies,
        )

    report: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pdf_name": pdf_path.name,
        "cases_file": cases_path.name,
        "pipeline": "Hybrid RRF + CrossEncoder reranker",
        "evidence_strategies": evidence_strategies,
        "evidence_strategy_labels": EVIDENCE_STRATEGY_LABELS,
        "reranked_candidate_k": candidate_k,
        "top_k": args.top_k,
        "num_ctx": args.num_ctx,
        "temperature": args.temperature,
        "models": [],
        "manual_scoring_scale": {
            "0": "incorrect or unsupported",
            "1": "partially correct or partially supported",
            "2": "fully correct and precisely supported",
        },
        "cases": [asdict(case) for case in cases],
    }

    for model in models:
        generator = OllamaGenerator(
            model=model,
            host=args.host,
            num_ctx=args.num_ctx,
            temperature=args.temperature,
        )
        for strategy in evidence_strategies:
            console_print("\n" + "=" * 80)
            console_print(f"Model: {model}")
            console_print(
                f"Evidence strategy: {EVIDENCE_STRATEGY_LABELS[strategy]}"
            )
            model_records: list[dict[str, Any]] = []

            for case in cases:
                results = evidence_by_case[case.case_id][strategy]
                started = perf_counter()
                try:
                    answer = generator.generate(case.question, results)
                except (ConnectionError, ResponseError, RuntimeError, ValueError) as error:
                    elapsed = perf_counter() - started
                    record = {
                        "case_id": case.case_id,
                        "question": case.question,
                        "retrieved_pages": ordered_unique(
                            [int(result["page_number"]) for result in results]
                        ),
                        "generation_seconds": elapsed,
                        "error": f"{type(error).__name__}: {error}",
                    }
                    model_records.append(record)
                    console_print("\n" + "-" * 80)
                    console_print(f"{case.case_id}: {case.question}")
                    console_print(
                        f"Generation failed after {elapsed:.3f} s: {error}"
                    )
                    continue

                elapsed = perf_counter() - started
                record = evaluate_answer(case, answer, results, elapsed)
                record["answer_source"] = generator.last_answer_source
                model_records.append(record)
                print_case(record)

            summary = make_summary(model_records)
            report["models"].append(
                {
                    "model": model,
                    "evidence_strategy": strategy,
                    "evidence_strategy_label": EVIDENCE_STRATEGY_LABELS[strategy],
                    "results": model_records,
                    "summary": summary,
                }
            )
            console_print("\nSummary:")
            console_print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.json_output is not None:
        save_json(args.json_output, report, args.overwrite)


if __name__ == "__main__":
    main()
