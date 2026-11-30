"""Run frozen table-calculation rules on held-out questions with fresh Top 3 retrieval.

Reference metadata is loaded only after all predictions have been recorded.
This is an offline evaluation: no Ollama call, download, or production change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from pypdf import PdfReader

from compare_generators import evaluate_answer, save_json
from compare_validated_table_calculation import Decision, audit, decide, find_table
from src.chunker import chunk_pages
from src.evaluation_cases import load_evaluation_cases
from src.hybrid_retriever import HybridRetriever
from src.pdf_reader import extract_pages
from src.reranker import RerankingRetriever


PROTOCOL_HASH_FIELDS = {
    "validator": "validator_sha256_before_case_creation",
    "parser": "parser_sha256_before_case_creation",
    "harness": "harness_sha256_before_case_creation",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_protocol_hash(
    frozen_hash: str | None, current_hash: str, regression: bool,
    component: str = "validator",
) -> None:
    if not isinstance(frozen_hash, str) or not frozen_hash:
        if not regression:
            raise ValueError(f"{component.capitalize()} hash is not pinned; refusing original holdout.")
    elif current_hash != frozen_hash and not regression:
        raise ValueError(
            f"{component.capitalize()} changed after holdout questions were created; refusing to score."
        )


def validate_protocol_hashes(
    protocol: dict, current_hashes: dict[str, str], regression: bool,
) -> dict[str, str | None]:
    """Require all three frozen components for an original holdout run."""
    frozen_hashes = {}
    for component, field in PROTOCOL_HASH_FIELDS.items():
        frozen_hash = protocol.get(field)
        validate_protocol_hash(frozen_hash, current_hashes[component], regression, component)
        frozen_hashes[component] = frozen_hash
    return frozen_hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--regression", action="store_true",
                        help="Score changed or unpinned rules as a regression, never as the original holdout.")
    args = parser.parse_args()
    pdf, cases_path = args.pdf.resolve(), args.cases.resolve()
    output = args.json_output.resolve()
    if output.exists():
        raise FileExistsError(f"Will not overwrite existing report: {output}")
    payload = json.loads(cases_path.read_text(encoding="utf-8"))
    script_dir = Path(__file__).parent
    current_hashes = {
        "validator": sha256(script_dir / "compare_validated_table_calculation.py"),
        "parser": sha256(script_dir / "compare_structured_table_evidence.py"),
        "harness": sha256(Path(__file__)),
    }
    frozen_hashes = validate_protocol_hashes(
        payload["protocol"], current_hashes, args.regression,
    )
    if sha256(pdf) != payload["source"]["pdf_sha256"]:
        raise ValueError("PDF does not match the pinned holdout source.")
    cases = load_evaluation_cases(cases_path)

    pages = extract_pages(pdf)
    chunks = chunk_pages(pages)
    hybrid = HybridRetriever(chunks)
    reranker = RerankingRetriever(hybrid)
    reader = PdfReader(pdf)
    records = []
    for case in cases:
        retrieval_started = perf_counter()
        sources = reranker.search(case.question, top_k=3)
        retrieval_seconds = perf_counter() - retrieval_started
        processing_started = perf_counter()
        table, page_number, reason = find_table(case.question, sources, reader)
        decision = (decide(case.question, table, page_number) if table is not None
                    else Decision("refused", reason))
        processing_seconds = perf_counter() - processing_started
        record = evaluate_answer(case, decision.answer, sources, 0.0)
        record.update({"decision": asdict(decision), "model_calls": 0,
                       "retrieval_seconds": retrieval_seconds,
                       "processing_seconds": processing_seconds})
        records.append(record)
        print(f"{case.case_id}: {record['retrieved_pages']} -> {decision.status} ({decision.reason})", flush=True)

    # Gold metadata is accessed only once all retrieval and answer decisions are frozen.
    references = {entry["case_id"]: entry["table_reference"] for entry in payload["cases"]}
    for case, record in zip(cases, records):
        decision = Decision(**record["decision"])
        reference = references[case.case_id]
        record["audit"] = audit(decision, case, reference)
        record["gold_page_in_top3"] = reference["physical_page"] in record["retrieved_pages"]

    report = {
        "method": ("post_fix_regression_with_fresh_hybrid_reranker_top3" if args.regression
                   else "frozen_rules_holdout_with_fresh_hybrid_reranker_top3"),
        "evaluation_kind": "regression_not_new_holdout" if args.regression else "original_holdout",
        "pdf_name": pdf.name,
        "pdf_sha256": sha256(pdf),
        "cases_file": cases_path.name,
        "cases_sha256": sha256(cases_path),
        "original_validator_sha256": frozen_hashes["validator"],
        "validator_sha256": current_hashes["validator"],
        "original_parser_sha256": frozen_hashes["parser"],
        "parser_sha256": current_hashes["parser"],
        "original_harness_sha256": frozen_hashes["harness"],
        "harness_sha256": current_hashes["harness"],
        "protocol_hashes_match": all(
            frozen_hashes[component] == current_hashes[component]
            for component in PROTOCOL_HASH_FIELDS
        ),
        "top_k": 3,
        "model_calls": 0,
        "timing_note": "retrieval_seconds and processing_seconds are separate; generation_seconds is zero.",
        "summary": {
            "cases": len(records),
            "answerable": sum(not case.should_refuse for case in cases),
            "required_refusals": sum(case.should_refuse for case in cases),
            "gold_page_in_top3": sum(record["gold_page_in_top3"] for record in records),
            "correct": sum(record["audit"]["pass"] for record in records),
            "answerable_correct": sum(record["audit"]["pass"] and not record["should_refuse"]
                                      for record in records),
            "required_refusals_correct": sum(record["audit"]["pass"] and record["should_refuse"]
                                             for record in records),
        },
        "results": records,
    }
    save_json(output, report, overwrite=False)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
