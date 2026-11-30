"""Deterministic page-level metrics for ranked retrieval results."""

from __future__ import annotations

import statistics
import unicodedata
from typing import Any, Iterable

from src.evaluation_cases import EvidenceGroup


DEFAULT_HIT_KS = (1, 3)
DEFAULT_MRR_DEPTH = 10
DEFAULT_CLAIM_COVERAGE_K = 3


def _validated_hit_ks(hit_ks: Iterable[int]) -> tuple[int, ...]:
    normalized = tuple(dict.fromkeys(hit_ks))
    if not normalized or any(
        isinstance(k, bool) or not isinstance(k, int) or k < 1
        for k in normalized
    ):
        raise ValueError("hit_ks must contain positive integers.")
    return normalized


def _ranked_pages(results: list[dict[str, Any]], depth: int) -> list[int]:
    ranked_pages = []
    for result in results[:depth]:
        page_number = result.get("page_number")
        if (
            isinstance(page_number, bool)
            or not isinstance(page_number, int)
            or page_number < 1
        ):
            raise ValueError(
                "Every retrieval result must contain a positive integer "
                "page_number."
            )
        ranked_pages.append(page_number)
    return ranked_pages


def evaluate_ranking(
    results: list[dict[str, Any]],
    supporting_pages: list[int],
    hit_ks: Iterable[int] = DEFAULT_HIT_KS,
    mrr_depth: int = DEFAULT_MRR_DEPTH,
) -> dict[str, Any]:
    """Score one ranking against any acceptable supporting PDF page."""
    normalized_hit_ks = _validated_hit_ks(hit_ks)
    if isinstance(mrr_depth, bool) or not isinstance(mrr_depth, int) or mrr_depth < 1:
        raise ValueError("mrr_depth must be a positive integer.")
    if mrr_depth < max(normalized_hit_ks):
        raise ValueError("mrr_depth must be at least the largest Hit@K value.")
    if not supporting_pages:
        raise ValueError("supporting_pages cannot be empty for retrieval metrics.")
    if any(
        isinstance(page, bool) or not isinstance(page, int) or page < 1
        for page in supporting_pages
    ):
        raise ValueError("supporting_pages must contain positive integers.")

    ranked_pages = _ranked_pages(results, mrr_depth)

    relevant_pages = set(supporting_pages)
    first_relevant_rank = next(
        (
            rank
            for rank, page_number in enumerate(ranked_pages, start=1)
            if page_number in relevant_pages
        ),
        None,
    )

    return {
        "hit_at": {
            k: any(page in relevant_pages for page in ranked_pages[:k])
            for k in normalized_hit_ks
        },
        "first_relevant_rank": first_relevant_rank,
        "reciprocal_rank": (
            0.0 if first_relevant_rank is None else 1.0 / first_relevant_rank
        ),
    }


def evaluate_claim_coverage(
    results: list[dict[str, Any]],
    evidence_groups: list[EvidenceGroup],
    k: int = DEFAULT_CLAIM_COVERAGE_K,
) -> dict[str, Any]:
    """Measure whether Top K covers every independently annotated claim."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")
    if not evidence_groups:
        raise ValueError("evidence_groups cannot be empty.")

    retrieved_pages = set(_ranked_pages(results, k))
    claim_matches = []
    for group in evidence_groups:
        if not group.supporting_pages:
            raise ValueError(
                "Every evidence group must contain supporting pages."
            )
        matched_pages = sorted(retrieved_pages.intersection(group.supporting_pages))
        claim_matches.append(
            {
                "claim": group.claim,
                "supporting_pages": list(group.supporting_pages),
                "matched_pages": matched_pages,
                "covered": bool(matched_pages),
            }
        )

    covered_claims = sum(match["covered"] for match in claim_matches)
    total_claims = len(claim_matches)
    return {
        "coverage_k": k,
        "covered_claims": covered_claims,
        "total_claims": total_claims,
        "claim_recall": covered_claims / total_claims,
        "full_evidence_coverage": covered_claims == total_claims,
        "claim_matches": claim_matches,
    }


def _normalized_evidence_text(value: str) -> str:
    """Normalize only case and whitespace for reproducible literal matching."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def evaluate_passage_coverage(
    results: list[dict[str, Any]],
    evidence_groups: list[EvidenceGroup],
    k: int = DEFAULT_CLAIM_COVERAGE_K,
) -> dict[str, Any]:
    """Match manually annotated evidence signatures inside actual Top K passages.

    Each inner signature requires all its phrases in one passage; alternatives
    are represented by separate inner signatures. This is an exact anchor
    check, not a semantic entailment judgment.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")
    if not evidence_groups:
        raise ValueError("evidence_groups cannot be empty.")
    if any(not group.passage_signatures for group in evidence_groups):
        raise ValueError("Every evidence group must have passage_signatures.")
    if any(
        not isinstance(signature, list)
        or not signature
        or any(not isinstance(phrase, str) or not phrase.strip() for phrase in signature)
        for group in evidence_groups
        for signature in group.passage_signatures
    ):
        raise ValueError("Passage signatures must contain non-empty phrases.")

    selected = results[:k]
    _ranked_pages(selected, k)
    normalized_results = []
    for result in selected:
        passage = result.get("text")
        if not isinstance(passage, str) or not passage.strip():
            raise ValueError("Every retrieval result must contain non-empty text.")
        normalized_results.append((result, _normalized_evidence_text(passage)))

    claim_matches = []
    for group in evidence_groups:
        if not group.supporting_pages:
            raise ValueError("Every evidence group must contain supporting pages.")
        matched_pages = sorted(
            {result["page_number"] for result in selected}
            .intersection(group.supporting_pages)
        )
        matched_sources = []
        for result, passage in normalized_results:
            if result["page_number"] not in group.supporting_pages:
                continue
            for signature_index, signature in enumerate(group.passage_signatures):
                if all(
                    _normalized_evidence_text(phrase) in passage
                    for phrase in signature
                ):
                    matched_sources.append(
                        {
                            "page_number": result["page_number"],
                            "chunk_index": result.get("chunk_index"),
                            "signature_index": signature_index,
                        }
                    )
        claim_matches.append(
            {
                "claim": group.claim,
                "supporting_pages": list(group.supporting_pages),
                "matched_pages": matched_pages,
                "matched_sources": matched_sources,
                "page_covered": bool(matched_pages),
                "passage_covered": bool(matched_sources),
            }
        )

    total_claims = len(claim_matches)
    page_covered_claims = sum(match["page_covered"] for match in claim_matches)
    passage_covered_claims = sum(
        match["passage_covered"] for match in claim_matches
    )
    return {
        "coverage_k": k,
        "page_covered_claims": page_covered_claims,
        "passage_covered_claims": passage_covered_claims,
        "total_claims": total_claims,
        "page_claim_recall": page_covered_claims / total_claims,
        "passage_claim_recall": passage_covered_claims / total_claims,
        "full_passage_coverage": passage_covered_claims == total_claims,
        "claim_matches": claim_matches,
    }


def summarize_metrics(
    records: list[dict[str, Any]],
    hit_ks: Iterable[int] = DEFAULT_HIT_KS,
    mrr_depth: int = DEFAULT_MRR_DEPTH,
) -> dict[str, float | int]:
    """Average query-level Hit@K and reciprocal-rank records."""
    normalized_hit_ks = _validated_hit_ks(hit_ks)
    if not records:
        raise ValueError("At least one metric record is required.")
    if isinstance(mrr_depth, bool) or not isinstance(mrr_depth, int) or mrr_depth < 1:
        raise ValueError("mrr_depth must be a positive integer.")

    summary: dict[str, float | int] = {
        "evaluated_queries": len(records),
    }
    for k in normalized_hit_ks:
        try:
            hits = [bool(record["hit_at"][k]) for record in records]
        except KeyError as error:
            raise ValueError(f"Metric records are missing Hit@{k}.") from error
        summary[f"hit_at_{k}"] = sum(hits) / len(hits)

    try:
        reciprocal_ranks = [float(record["reciprocal_rank"]) for record in records]
    except KeyError as error:
        raise ValueError("Metric records are missing reciprocal_rank.") from error
    summary[f"mrr_at_{mrr_depth}"] = statistics.fmean(reciprocal_ranks)
    return summary


def summarize_claim_coverage(
    records: list[dict[str, Any]],
    k: int = DEFAULT_CLAIM_COVERAGE_K,
) -> dict[str, float | int]:
    """Aggregate micro claim recall and full-coverage query rate."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")
    if not records:
        raise ValueError("At least one claim-coverage record is required.")
    if any(record.get("coverage_k") != k for record in records):
        raise ValueError(f"Claim-coverage records must use k={k}.")

    try:
        covered_claims = sum(int(record["covered_claims"]) for record in records)
        total_claims = sum(int(record["total_claims"]) for record in records)
        fully_covered = sum(
            bool(record["full_evidence_coverage"]) for record in records
        )
    except KeyError as error:
        raise ValueError("Malformed claim-coverage metric record.") from error
    if total_claims < 1:
        raise ValueError("Claim-coverage records must contain claims.")

    return {
        "claim_evaluated_queries": len(records),
        "evaluated_claims": total_claims,
        f"claim_recall_at_{k}": covered_claims / total_claims,
        f"full_evidence_coverage_at_{k}": fully_covered / len(records),
    }
