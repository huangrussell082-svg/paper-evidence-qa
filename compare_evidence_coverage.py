"""Audit page hits against manually annotated phrases in actual Top K passages.

This offline check reads a saved compare_generators report. It does not call
Ollama, rerun retrieval, or modify the interactive answer pipeline. Each
passage_signatures option is a set of literal phrases that must all occur in
one retrieved passage on a declared supporting page. Alternative options are
ORed. A match indicates that annotated evidence is present, not that a model
interpreted it correctly or that the answer is factually valid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.evaluation_cases import EvaluationCase, load_evaluation_cases
from src.retrieval_metrics import evaluate_passage_coverage


def load_saved_results(
    path: Path,
    cases: list[EvaluationCase],
    model: str,
    strategy: str,
) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    runs = [
        run for run in payload.get("models", [])
        if run.get("model") == model
        and run.get("evidence_strategy") == strategy
    ]
    if len(runs) != 1:
        raise ValueError(
            f"Expected exactly one {model!r}/{strategy!r} run; found {len(runs)}."
        )
    records = runs[0].get("results", [])
    by_id = {record["case_id"]: record for record in records}
    required_ids = {case.case_id for case in cases if not case.should_refuse}
    if len(by_id) != len(records) or not required_ids.issubset(by_id):
        raise ValueError("Saved report has duplicate or missing answerable cases.")
    for case in cases:
        if case.case_id in by_id:
            record = by_id[case.case_id]
            if record.get("question") != case.question:
                raise ValueError(f"Question mismatch for {case.case_id}.")
            if not isinstance(record.get("retrieved_sources"), list):
                raise ValueError(f"Missing retrieved sources for {case.case_id}.")
    return by_id


def audit_report(
    cases: list[EvaluationCase],
    saved_results: dict[str, dict[str, Any]],
    k: int,
) -> dict[str, Any]:
    records = []
    for case in cases:
        if case.should_refuse:
            continue
        if not case.evidence_groups:
            raise ValueError(f"Case {case.case_id} has no evidence groups.")
        coverage = evaluate_passage_coverage(
            saved_results[case.case_id]["retrieved_sources"],
            case.evidence_groups,
            k=k,
        )
        records.append({"case_id": case.case_id, "question": case.question, **coverage})

    if not records:
        raise ValueError("No answerable cases are available for passage coverage.")
    total_claims = sum(record["total_claims"] for record in records)
    page_claims = sum(record["page_covered_claims"] for record in records)
    passage_claims = sum(record["passage_covered_claims"] for record in records)
    return {
        "summary": {
            "answerable_cases": len(records),
            "total_claims": total_claims,
            "page_covered_claims": page_claims,
            "passage_covered_claims": passage_claims,
            "page_claim_recall": page_claims / total_claims,
            "passage_claim_recall": passage_claims / total_claims,
            "fully_passage_covered_cases": sum(
                record["full_passage_coverage"] for record in records
            ),
        },
        "results": records,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--evidence-report", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--evidence-strategy", default="diversity")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--json-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = load_evaluation_cases(args.cases)
    saved = load_saved_results(
        args.evidence_report, cases, args.model, args.evidence_strategy
    )
    audit = audit_report(cases, saved, args.top_k)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "cases_file": args.cases.name,
        "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "evidence_report": args.evidence_report.name,
        "evidence_report_sha256": hashlib.sha256(
            args.evidence_report.read_bytes()
        ).hexdigest(),
        "model": args.model,
        "evidence_strategy": args.evidence_strategy,
        "top_k": args.top_k,
        "method": (
            "Literal phrase anchors: all phrases in one signature must appear "
            "in one retrieved passage on a supporting page; alternative "
            "signatures are ORed. This does not establish semantic entailment."
        ),
        **audit,
    }
    if args.json_output is not None:
        output = args.json_output.expanduser().resolve()
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON report: {output}")
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    for record in report["results"]:
        for match in record["claim_matches"]:
            if match["page_covered"] and not match["passage_covered"]:
                print(f"Page hit without passage evidence: {record['case_id']}: {match['claim']}")


if __name__ == "__main__":
    main()
