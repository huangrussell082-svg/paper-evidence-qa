import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

from src.chunker import chunk_pages
from src.evidence_selector import select_diverse_evidence
from src.evaluation_cases import load_evaluation_cases, select_cases
from src.pdf_reader import extract_pages
from src.hybrid_retriever import HybridRetriever
from src.reranker import RerankingRetriever
from src.retrieval_metrics import (
    DEFAULT_CLAIM_COVERAGE_K,
    DEFAULT_HIT_KS,
    DEFAULT_MRR_DEPTH,
    evaluate_claim_coverage,
    evaluate_ranking,
    summarize_claim_coverage,
    summarize_metrics,
)


DISPLAY_TOP_K = 3
DIVERSE_METHOD_NAME = "Hybrid + Reranker + Diversity"


def console_safe_text(value: object) -> str:
    """Replace characters unsupported by the Windows parent console."""
    text = str(value)
    if sys.platform != "win32":
        return text
    # ``conda run`` uses UTF-8 for the child process but may still print the
    # captured output through a legacy Windows ANSI console in its parent.
    # Sanitize console-only text to that ANSI code page; JSON remains UTF-8.
    encoding = "mbcs"
    try:
        return text.encode(encoding, errors="replace").decode(encoding)
    except LookupError:
        # Keeps tests and unusual Python builds portable when ``mbcs`` is
        # unavailable outside Windows.
        return text.encode("ascii", errors="replace").decode("ascii")


def console_print(*values: object, sep: str = " ", end: str = "\n") -> None:
    print(*(console_safe_text(value) for value in values), sep=sep, end=end)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare retrieval methods on a PDF and JSON case set."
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


def print_results(name: str, results: list[dict]) -> None:
    console_print(f"\n{name}")

    for rank, result in enumerate(results, start=1):
        preview = " ".join(result["text"].split())[:300]

        if "rerank_score" in result:
            tfidf_rank = result["tfidf_rank"] or "-"
            embedding_rank = result["embedding_rank"] or "-"
            score_details = (
                f"reranker={result['rerank_score']:.3f} "
                f"| RRF={result['rrf_score']:.5f} "
                f"| TF-IDF rank={tfidf_rank} "
                f"| embedding rank={embedding_rank}"
            )
        elif "rrf_score" in result:
            tfidf_rank = result["tfidf_rank"] or "-"
            embedding_rank = result["embedding_rank"] or "-"
            score_details = (
                f"RRF={result['rrf_score']:.5f} "
                f"| TF-IDF rank={tfidf_rank} "
                f"| embedding rank={embedding_rank}"
            )
        else:
            score_details = f"score={result['score']:.3f}"

        console_print(
            f"[{rank}] Page {result['page_number']} "
            f"| {score_details}"
        )
        console_print(preview)


def print_query_metrics(record: dict) -> None:
    first_rank = record["first_relevant_rank"] or "-"
    hit_details = " | ".join(
        f"Hit@{k}={'PASS' if passed else 'MISS'}"
        for k, passed in record["hit_at"].items()
    )
    console_print(
        f"Metrics: {hit_details} | first relevant rank={first_rank} "
        f"| reciprocal rank={record['reciprocal_rank']:.3f}"
    )


def print_claim_metrics(record: dict[str, Any]) -> None:
    status = "PASS" if record["full_evidence_coverage"] else "MISS"
    console_print(
        f"Claim coverage@{record['coverage_k']}: "
        f"{record['covered_claims']}/{record['total_claims']} "
        f"| recall={record['claim_recall']:.3f} "
        f"| full coverage={status}"
    )


def print_metric_summary(summaries: dict[str, dict]) -> None:
    console_print("\n" + "=" * 80)
    console_print("Retrieval metric summary")
    console_print(
        f"{'Retriever':<24} "
        f"{'Queries':>7} "
        f"{'Hit@1':>8} "
        f"{'Hit@3':>8} "
        f"{'MRR@10':>8} "
        f"{'Claim R@3':>10} "
        f"{'Full@3':>8}"
    )
    console_print("-" * 88)
    for name, summary in summaries.items():
        claim_recall = summary.get("claim_recall_at_3")
        full_coverage = summary.get("full_evidence_coverage_at_3")
        claim_text = "N/A" if claim_recall is None else f"{claim_recall:.3f}"
        full_text = "N/A" if full_coverage is None else f"{full_coverage:.3f}"
        console_print(
            f"{name:<24} "
            f"{summary['evaluated_queries']:>7} "
            f"{summary['hit_at_1']:>8.3f} "
            f"{summary['hit_at_3']:>8.3f} "
            f"{summary['mrr_at_10']:>8.3f} "
            f"{claim_text:>10} "
            f"{full_text:>8}"
        )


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
    pdf_path = args.pdf.expanduser().resolve()
    cases_path = args.cases.expanduser().resolve()

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Input file must be a PDF: {pdf_path}")

    cases = select_cases(
        load_evaluation_cases(cases_path),
        include_refusal_cases=args.include_refusal_case,
    )
    pages = extract_pages(pdf_path)
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError(
            "No extractable text was found. The PDF may require OCR."
        )

    console_print("Building retrieval indexes...")
    hybrid = HybridRetriever(chunks, exclude_references=False)
    reranker = RerankingRetriever(hybrid)

    tfidf = hybrid.tfidf
    semantic = hybrid.semantic
    retrievers = {
        "TF-IDF": tfidf,
        "Embedding": semantic,
        "Hybrid RRF": hybrid,
        "Hybrid + Reranker": reranker,
    }
    method_names = [*retrievers, DIVERSE_METHOD_NAME]
    metric_records: dict[str, list[dict]] = {
        name: [] for name in method_names
    }
    claim_records: dict[str, list[dict]] = {
        name: [] for name in method_names
    }
    report_records: dict[str, list[dict[str, Any]]] = {
        name: [] for name in method_names
    }

    console_print(
        f"Indexed chunks: TF-IDF={len(tfidf.chunks)}, "
        f"embedding={len(semantic.chunks)}"
    )

    for case in cases:
        console_print("\n" + "=" * 80)
        console_print(f"{case.case_id}: {case.question}")
        console_print(f"Reference pages: {case.supporting_pages}")
        results_by_method = {
            name: retriever.search(
                case.question,
                top_k=DEFAULT_MRR_DEPTH,
            )
            for name, retriever in retrievers.items()
        }
        results_by_method[DIVERSE_METHOD_NAME] = select_diverse_evidence(
            results_by_method["Hybrid + Reranker"],
            top_k=DEFAULT_MRR_DEPTH,
        )

        for name, results in results_by_method.items():
            print_results(name, results[:DISPLAY_TOP_K])
            report_record: dict[str, Any] = {
                "case_id": case.case_id,
                "question": case.question,
                "supporting_pages": case.supporting_pages,
                "should_refuse": case.should_refuse,
                "ranked_results": results,
                "ranking_metrics": None,
                "claim_coverage": None,
            }
            if case.should_refuse:
                console_print("Metrics: N/A for deliberate refusal cases")
                report_records[name].append(report_record)
                continue

            record = evaluate_ranking(
                results,
                supporting_pages=case.supporting_pages,
                hit_ks=DEFAULT_HIT_KS,
                mrr_depth=DEFAULT_MRR_DEPTH,
            )
            metric_records[name].append(record)
            report_record["ranking_metrics"] = record
            print_query_metrics(record)

            if case.evidence_groups:
                claim_record = evaluate_claim_coverage(
                    results,
                    evidence_groups=case.evidence_groups,
                    k=DEFAULT_CLAIM_COVERAGE_K,
                )
                claim_records[name].append(claim_record)
                report_record["claim_coverage"] = claim_record
                print_claim_metrics(claim_record)
            else:
                console_print("Claim coverage: N/A (no evidence_groups)")
            report_records[name].append(report_record)

    summaries = {}
    for name, records in metric_records.items():
        if not records:
            continue
        summary = summarize_metrics(
            records,
            hit_ks=DEFAULT_HIT_KS,
            mrr_depth=DEFAULT_MRR_DEPTH,
        )
        if claim_records[name]:
            summary.update(
                summarize_claim_coverage(
                    claim_records[name],
                    k=DEFAULT_CLAIM_COVERAGE_K,
                )
            )
        summaries[name] = summary
    print_metric_summary(summaries)

    if args.json_output is not None:
        report = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "pdf_name": pdf_path.name,
            "cases_file": cases_path.name,
            "retrieval_depth": DEFAULT_MRR_DEPTH,
            "display_top_k": DISPLAY_TOP_K,
            "claim_coverage_k": DEFAULT_CLAIM_COVERAGE_K,
            "cases": [asdict(case) for case in cases],
            "retrievers": [
                {
                    "name": name,
                    "results": report_records[name],
                    "summary": summaries.get(name),
                }
                for name in method_names
            ],
        }
        save_json(args.json_output, report, args.overwrite)


if __name__ == "__main__":
    main()
