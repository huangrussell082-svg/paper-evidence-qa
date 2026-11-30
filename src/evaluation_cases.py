"""Load document-specific evaluation cases from a JSON file."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvidenceGroup:
    """One atomic answer claim and the pages that can support it."""

    claim: str
    supporting_pages: list[int]
    passage_signatures: list[list[str]] = field(default_factory=list)


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    question: str
    expected_answer: str
    supporting_pages: list[int]
    should_refuse: bool = False
    evidence_groups: list[EvidenceGroup] = field(default_factory=list)


def _require_non_empty_string(
    record: dict[str, Any],
    field: str,
    case_position: int,
) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Case {case_position} field '{field}' must be a non-empty string."
        )
    return value.strip()


def _validate_pages(value: Any, field_name: str, case_id: str) -> list[int]:
    if not isinstance(value, list) or any(
        isinstance(page, bool) or not isinstance(page, int) or page < 1
        for page in value
    ):
        raise ValueError(
            f"Case {case_id} field '{field_name}' must be a list "
            "of positive integers."
        )
    return value


def load_evaluation_cases(path: Path) -> list[EvaluationCase]:
    """Read and validate evaluation cases from ``{"cases": [...]}`` JSON."""
    cases_path = path.expanduser().resolve()
    if not cases_path.is_file():
        raise FileNotFoundError(f"Evaluation cases not found: {cases_path}")

    try:
        payload = json.loads(cases_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid evaluation cases JSON: {cases_path}: {error}"
        ) from error

    if not isinstance(payload, dict) or not isinstance(payload.get("cases"), list):
        raise ValueError("Evaluation JSON must contain a 'cases' list.")
    if not payload["cases"]:
        raise ValueError("Evaluation JSON must contain at least one case.")

    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()

    for position, record in enumerate(payload["cases"], start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Case {position} must be a JSON object.")

        case_id = _require_non_empty_string(record, "case_id", position)
        question = _require_non_empty_string(record, "question", position)
        expected_answer = _require_non_empty_string(
            record,
            "expected_answer",
            position,
        )

        if case_id in seen_ids:
            raise ValueError(f"Duplicate evaluation case_id: {case_id}")
        seen_ids.add(case_id)

        supporting_pages = _validate_pages(
            record.get("supporting_pages"),
            "supporting_pages",
            case_id,
        )

        should_refuse = record.get("should_refuse", False)
        if not isinstance(should_refuse, bool):
            raise ValueError(
                f"Case {case_id} field 'should_refuse' must be true or false."
            )
        if should_refuse and supporting_pages:
            raise ValueError(
                f"Refusal case {case_id} must not declare supporting pages."
            )
        if not should_refuse and not supporting_pages:
            raise ValueError(
                f"Answerable case {case_id} must declare supporting pages."
            )

        evidence_groups_value = record.get("evidence_groups", [])
        if not isinstance(evidence_groups_value, list):
            raise ValueError(
                f"Case {case_id} field 'evidence_groups' must be a list."
            )
        if should_refuse and evidence_groups_value:
            raise ValueError(
                f"Refusal case {case_id} must not declare evidence groups."
            )

        evidence_groups: list[EvidenceGroup] = []
        for group_position, group in enumerate(evidence_groups_value, start=1):
            if not isinstance(group, dict):
                raise ValueError(
                    f"Case {case_id} evidence group {group_position} "
                    "must be a JSON object."
                )
            claim = _require_non_empty_string(
                group,
                "claim",
                group_position,
            )
            group_pages = _validate_pages(
                group.get("supporting_pages"),
                "evidence_groups.supporting_pages",
                case_id,
            )
            if not group_pages:
                raise ValueError(
                    f"Case {case_id} evidence group {group_position} "
                    "must declare at least one supporting page."
                )
            undeclared_pages = sorted(set(group_pages) - set(supporting_pages))
            if undeclared_pages:
                raise ValueError(
                    f"Case {case_id} evidence group {group_position} uses "
                    f"pages not listed in supporting_pages: {undeclared_pages}"
                )
            signatures_value = group.get("passage_signatures", [])
            if not isinstance(signatures_value, list):
                raise ValueError(
                    f"Case {case_id} evidence group {group_position} "
                    "passage_signatures must be a list."
                )
            passage_signatures: list[list[str]] = []
            for option in signatures_value:
                if not isinstance(option, list) or not option or any(
                    not isinstance(phrase, str) or not phrase.strip()
                    for phrase in option
                ):
                    raise ValueError(
                        f"Case {case_id} evidence group {group_position} "
                        "each passage signature must be a non-empty list "
                        "of non-empty strings."
                    )
                passage_signatures.append([phrase.strip() for phrase in option])
            evidence_groups.append(
                EvidenceGroup(
                    claim=claim,
                    supporting_pages=group_pages,
                    passage_signatures=passage_signatures,
                )
            )

        cases.append(
            EvaluationCase(
                case_id=case_id,
                question=question,
                expected_answer=expected_answer,
                supporting_pages=supporting_pages,
                should_refuse=should_refuse,
                evidence_groups=evidence_groups,
            )
        )

    return cases


def select_cases(
    cases: list[EvaluationCase],
    include_refusal_cases: bool,
) -> list[EvaluationCase]:
    """Optionally exclude deliberate refusal controls from an evaluation."""
    selected = (
        cases
        if include_refusal_cases
        else [case for case in cases if not case.should_refuse]
    )
    if not selected:
        raise ValueError("No evaluation cases remain after applying filters.")
    return selected
