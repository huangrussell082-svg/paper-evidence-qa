"""Offline, deterministic field-validation and exact-table-arithmetic experiment.

The decision path reads only the question and the parsed PDF table on a saved
Top-3 page. Gold answers and table_reference are used only by the final audit.
This deliberately does not change the interactive RAG application or call an LLM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import perf_counter

from pypdf import PdfReader

from compare_generators import evaluate_answer, save_json
from compare_structured_table_evidence import ParsedTable, parse_numbered_table
from compare_table_evidence import BASE, TABLE_QUERY_PATTERN, load_experiment_evidence
from src.generator import DEFAULT_GENERATION_MODEL_NAME
from src.prompt_builder import INSUFFICIENT_EVIDENCE_MESSAGE


NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?")
TOKEN = re.compile(r"[a-z]+|\d+[a-z]*", re.I)
SUBROW = re.compile(r"(?:w/o\.?|only)\s+", re.I)


@dataclass(frozen=True)
class Decision:
    status: str
    reason: str
    page_number: int | None = None
    column: str | None = None
    rows: tuple[str, ...] = ()
    values: tuple[str, ...] = ()
    difference: str | None = None
    unit: str | None = None
    answer: str = INSUFFICIENT_EVIDENCE_MESSAGE


def tokens(text: str) -> tuple[str, ...]:
    compact = re.sub(r"(\d+)\s+B\b", r"\1B", text, flags=re.I)
    return tuple(TOKEN.findall(compact.lower()))


def spans(haystack: tuple[str, ...], needle: tuple[str, ...]) -> list[tuple[int, int]]:
    return [(i, i + len(needle)) for i in range(len(haystack) - len(needle) + 1)
            if haystack[i:i + len(needle)] == needle]


def resolve_column(question: str, table: ParsedTable) -> tuple[int | None, str]:
    q = tokens(question)
    lower = question.lower()
    if re.search(r"confidence\s+interval|\bci\b", lower):
        matches = [i for i, col in enumerate(table.columns)
                   if "confidence" in col.lower() and "interval" in col.lower()]
        return (matches[0], "matched") if len(matches) == 1 else (None, "missing_confidence_interval")

    metric_terms = {"accuracy": "acc", "precision": "pre", "recall": "rec"}
    requested = [short for word, short in metric_terms.items() if word in q]
    if spans(q, ("fact", "score")) or "factuality" in q:
        requested.append("FS")
    if len(set(requested)) > 1:
        return None, "ambiguous_metric"
    if any("." in column for column in table.columns):
        groups = {column.split(".", 1)[0].lower() for column in table.columns}
        matched_groups = [group for group in groups if spans(q, tokens(group))]
        if len(matched_groups) != 1 or len(requested) != 1:
            return None, "ambiguous_group_or_metric"
        wanted = f"{matched_groups[0]}.{requested[0]}".lower()
        matches = [i for i, col in enumerate(table.columns) if col.lower() == wanted]
        return (matches[0], "matched") if len(matches) == 1 else (None, "missing_group_metric_field")

    if len(table.columns) == 1:
        column = table.columns[0].lower()
        if spans(q, tokens(column)):
            return 0, "matched"
        if "instance" in column and "instance" in lower:
            return 0, "matched"
        return None, "unconfirmed_single_column"
    matches = [i for i, col in enumerate(table.columns) if spans(q, tokens(col))]
    if not matches and re.search(r"execut(?:ion|ing)\s+time", lower):
        matches = [i for i, col in enumerate(table.columns)
                   if re.search(r"execut(?:ion|ing)\s+time", col, re.I)]
    return (matches[0], "matched") if len(matches) == 1 else (None, "ambiguous_or_missing_column")


def row_paths(table: ParsedTable) -> list[tuple[str, str, list[str]]]:
    parent = ""
    output = []
    for label, values in table.rows:
        if SUBROW.match(label):
            output.append((f"{parent} > {label}" if parent else label, label, values))
        else:
            parent = label
            output.append((label, label, values))
    return output


def resolve_rows(question: str, table: ParsedTable) -> tuple[list[tuple[str, list[str]]] | None, str]:
    q = tokens(question)
    paths = row_paths(table)
    parents = [(path, values) for path, _, values in paths if " > " not in path]
    prefix_counts = Counter(tokens(label)[:2] for label, _ in parents)
    initial_counts = Counter(tokens(label)[:1] for label, _ in parents)
    parent_mentions: list[tuple[int, int, str, list[str]]] = []
    for label, values in parents:
        row_tokens = tokens(label)
        found = spans(q, row_tokens)
        if not found and len(row_tokens) >= 2 and prefix_counts[row_tokens[:2]] == 1:
            found = spans(q, row_tokens[:2])
        if (not found and initial_counts[row_tokens[:1]] == 1
                and re.match(r"^[A-Z]{3,}\b", label)):
            found = spans(q, row_tokens[:1])
        parent_mentions.extend((start, end, label, values) for start, end in found)

    # A short name inside a longer named model is not a separate mention.
    parent_mentions = [item for item in parent_mentions if not any(
        other is not item and other[0] <= item[0] and item[1] <= other[1]
        and (other[1] - other[0]) > (item[1] - item[0])
        for other in parent_mentions)]
    parent_mentions.sort(key=lambda item: item[0])

    children: list[tuple[int, int, str, list[str]]] = []
    for path, child, values in paths:
        if " > " not in path:
            continue
        parent, _ = path.split(" > ", 1)
        if re.match(r"w/o\.?\s+", child, re.I):
            if not any(word in q for word in ("without", "removed", "removing")):
                continue
            operation = re.sub(r"^w/o\.?\s+", "", child, flags=re.I)
        else:
            operation = child
        for start, end in spans(q, tokens(operation)):
            previous = [mention for mention in parent_mentions if mention[1] <= start]
            if previous and previous[-1][2] == parent:
                children.append((start, end, path, values))

    child_parents = {path.split(" > ", 1)[0] for _, _, path, _ in children}
    keep_ablation_baseline = (len(parent_mentions) == 1 and len(children) == 1
                              and " > w/o" in children[0][2].lower())
    matches = [mention for mention in parent_mentions
               if mention[2] not in child_parents or keep_ablation_baseline]
    matches.extend(children)
    matches.sort(key=lambda item: item[0])
    if len(matches) != 2 or matches[0][0] == matches[1][0]:
        return None, "rows_not_unique_pair"
    return [(path, values) for _, _, path, values in matches], "matched"


def exact_number(cell: str) -> Decimal | None:
    if NUMBER.fullmatch(cell.replace(",", "")) is None:
        return None
    try:
        return Decimal(cell.replace(",", ""))
    except InvalidOperation:
        return None


def choose_unit(question: str, column: str) -> str | None:
    text = f"{question} {column}".lower()
    if "instance" in text and "time" not in text:
        return "instances"
    if "time" in text and ("second" in text or "(s)" in text):
        return "seconds"
    if any(term in text for term in ("accuracy", "precision", "recall", ".acc", ".pre", ".rec")):
        return "percentage points"
    if "fact score" in text and column.lower().endswith(".fs"):
        return "points"
    return None


def decide(question: str, table: ParsedTable, page_number: int) -> Decision:
    column_index, reason = resolve_column(question, table)
    if column_index is None:
        return Decision("refused", reason, page_number)
    question_tokens = tokens(question)
    comparison_words = {"difference", "higher", "lower", "longer", "shorter",
                        "more", "fewer", "less", "decrease", "increase",
                        "drop", "gain", "gap", "change", "improvement"}
    if not (comparison_words.intersection(question_tokens)
            or spans(question_tokens, ("how", "much"))):
        return Decision("refused", "not_a_supported_comparison", page_number,
                        table.columns[column_index])
    selected, reason = resolve_rows(question, table)
    if selected is None:
        return Decision("refused", reason, page_number, table.columns[column_index])
    (name_a, cells_a), (name_b, cells_b) = selected
    cell_a, cell_b = cells_a[column_index], cells_b[column_index]
    value_a, value_b = exact_number(cell_a), exact_number(cell_b)
    if value_a is None or value_b is None:
        return Decision("refused", "non_scalar_numeric_cell", page_number, table.columns[column_index])
    unit = choose_unit(question, table.columns[column_index])
    if unit is None:
        return Decision("refused", "unconfirmed_unit", page_number, table.columns[column_index])
    signed_difference = value_a - value_b
    positive_direction = any(term in question_tokens for term in ("higher", "longer", "more", "decrease", "increase"))
    negative_direction = any(term in question_tokens for term in ("lower", "shorter", "fewer", "less"))
    if positive_direction and negative_direction:
        return Decision("refused", "ambiguous_comparison_direction", page_number, table.columns[column_index])
    if (positive_direction and signed_difference < 0) or (negative_direction and signed_difference > 0):
        return Decision("refused", "direction_conflicts_with_question", page_number, table.columns[column_index])
    formatted = format(abs(signed_difference), "f")
    answer = (f"{name_a}: {cell_a}; {name_b}: {cell_b}. "
              f"The difference is {formatted} {unit}. [Page {page_number}]")
    return Decision("calculated", "unique_field_and_rows", page_number,
                    table.columns[column_index], (name_a, name_b),
                    (cell_a, cell_b), formatted, unit, answer)


def find_table(question: str, sources: list[dict], reader: PdfReader) -> tuple[ParsedTable | None, int | None, str]:
    number_match = TABLE_QUERY_PATTERN.search(question)
    if number_match is None:
        return None, None, "no_explicit_table"
    number = int(number_match.group(1))
    found = []
    for page_number in dict.fromkeys(source["page_number"] for source in sources):
        if 1 <= page_number <= len(reader.pages):
            table = parse_numbered_table(reader.pages[page_number - 1], number)
            if table is not None:
                found.append((table, page_number))
    if len(found) != 1:
        return None, None, "table_not_unambiguously_parsed_in_top3"
    return found[0][0], found[0][1], "matched"


def reference_column_matches(actual: str | None, expected: str) -> bool:
    if actual is None:
        return False
    actual_tokens, expected_tokens = tokens(actual), tokens(expected)
    if actual_tokens == expected_tokens:
        return True
    if "." in actual:
        group, metric = actual.split(".", 1)
        aliases = {
            "acc": ("accuracy", "acc"),
            "pre": ("precision", "pre"),
            "rec": ("recall", "rec"),
            "fs": ("fact", "factuality", "fs"),
        }
        return (bool(spans(expected_tokens, tokens(group)))
                and any(alias in expected_tokens for alias in aliases.get(metric.lower(), ())))
    if ("executing" in actual_tokens and "time" in actual_tokens
            and "execution" in expected_tokens and "time" in expected_tokens):
        return True
    removable = {"the", "number", "of"}
    return (tuple(token for token in actual_tokens if token not in removable)
            == tuple(token for token in expected_tokens if token not in removable))


def reference_rows_match(actual: tuple[str, ...], expected: list[str]) -> bool:
    if len(actual) != len(expected) or len(actual) != 2:
        return False
    for index, (actual_label, expected_label) in enumerate(zip(actual, expected)):
        if " > " in expected_label:
            if " > " not in actual_label:
                return False
            actual_parent, actual_child = actual_label.split(" > ", 1)
            expected_parent, expected_child = expected_label.split(" > ", 1)
            if tokens(actual_parent) != tokens(expected_parent) or tokens(actual_child) != tokens(expected_child):
                return False
        elif " > " in actual_label:
            actual_parent, actual_child = actual_label.split(" > ", 1)
            if (tokens(actual_child) != tokens(expected_label)
                    or index == 0 or tokens(actual_parent) != tokens(expected[0])):
                return False
        elif not spans(tokens(actual_label), tokens(expected_label)):
            return False
        elif spans(tokens(actual_label), tokens(expected_label))[0][0] != 0:
            return False
    return True


def audit(decision: Decision, case: object, reference: dict) -> dict:
    """Gold information is consulted only after a decision has been frozen."""
    if case.should_refuse:
        return {"pass": decision.status == "refused", "type": "required_refusal"}
    if decision.status != "calculated":
        return {"pass": False, "type": "answerable_refused"}
    checks = {
        "page": decision.page_number == reference["physical_page"],
        "rows": reference_rows_match(decision.rows, reference["rows"]),
        "column": reference_column_matches(decision.column, reference["column"]),
        "values": [Decimal(value.replace(",", "")) for value in decision.values]
                  == [Decimal(str(value)) for value in reference["values"]],
        "difference": Decimal(decision.difference) == Decimal(str(reference["expected_difference"])),
        "unit": decision.unit == reference["difference_unit"],
    }
    return {"pass": all(checks.values()), "type": "exact_cell_arithmetic", "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--evidence-report", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_GENERATION_MODEL_NAME)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace only the explicitly named experiment report.")
    args = parser.parse_args()
    pdf, cases_path, evidence_path = (path.resolve() for path in
                                      (args.pdf, args.cases, args.evidence_report))
    cases, fixed = load_experiment_evidence(pdf, cases_path, evidence_path, args.model,
                                            "reranker", 0, 1200)
    reader = PdfReader(pdf)
    records = []
    for case in cases:
        sources = fixed[case.case_id][BASE]
        started = perf_counter()
        table, page_number, reason = find_table(case.question, sources, reader)
        decision = (decide(case.question, table, page_number) if table is not None
                    else Decision("refused", reason))
        elapsed = perf_counter() - started
        record = evaluate_answer(case, decision.answer, sources, 0.0)
        record.update({"decision": asdict(decision),
                       "method": "deterministic_no_llm", "model_calls": 0,
                       "processing_seconds": elapsed})
        records.append(record)
    # Load gold metadata only after every decision has been made.
    references = {entry["case_id"]: entry["table_reference"] for entry in
                  json.loads(cases_path.read_text(encoding="utf-8"))["cases"]}
    for case, record in zip(cases, records):
        decision = Decision(**record["decision"])
        record["audit"] = audit(decision, case, references[case.case_id])
        print(f"{case.case_id}: {decision.status} ({decision.reason}); audit={record['audit']['pass']}")
    payload = {
        "method": "offline_deterministic_field_validation_and_decimal_arithmetic",
        "timing_note": "processing_seconds includes PDF text extraction and validation; generation_seconds is zero because no model is called. Not a model-latency A/B.",
        "scope": "only explicit Table N on saved Hybrid + Reranker Top 3 pages",
        "gold_usage": "only in audit, never in selection or calculation",
        "model_calls": 0,
        "pdf_name": pdf.name,
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "cases_file": cases_path.name,
        "cases_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(),
        "evidence_report": evidence_path.name,
        "evidence_report_sha256": hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
        "summary": {"cases": len(records), "audit_passed": sum(r["audit"]["pass"] for r in records),
                    "calculated": sum(r["decision"]["status"] == "calculated" for r in records),
                    "refused": sum(r["decision"]["status"] == "refused" for r in records)},
        "results": records,
    }
    save_json(args.json_output, payload, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
