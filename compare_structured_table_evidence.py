"""Offline A/B of saved Top 3 against conservatively structured PDF tables.

Only pages already represented in the saved Top 3 are inspected. The parser
uses PDF text and the explicit Table N in the question, never reference answers,
gold pages, or table_reference metadata. Unparseable tables fall back to Top 3.
This is an experiment, not part of the interactive application.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from ollama import ResponseError
from pypdf import PdfReader

from compare_generators import evaluate_answer, make_summary, save_json
from compare_table_evidence import BASE, TABLE_QUERY_PATTERN, load_experiment_evidence, word_count
from src.context_builder import build_context
from src.generator import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_GENERATION_MODEL_NAME,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_TEMPERATURE,
    OllamaGenerator,
)
from src.prompt_builder import build_answer_prompt


STRUCTURED = "structured_table"
VARIANTS = (BASE, STRUCTURED)
CELL_PATTERN = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:~\d+(?:\.\d+)?)?%?|[–—-]")
RANGE_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*[∼~]\s*(\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class ParsedTable:
    number: int
    caption: str
    caption_side: str
    columns: list[str]
    rows: list[tuple[str, list[str]]]


def variant_order(case_index: int, repeat_index: int) -> tuple[str, str]:
    return VARIANTS if (case_index + repeat_index) % 2 == 0 else VARIANTS[::-1]


def parse_numeric_row(line: str) -> tuple[str, list[str]] | None:
    tokens = RANGE_PATTERN.sub(r"\1~\2", line.strip()).split()
    end = len(tokens)
    while end > 0 and CELL_PATTERN.fullmatch(tokens[end - 1]):
        end -= 1
    label = " ".join(tokens[:end])
    values = tokens[end:]
    if not values or not any(any(char.isdigit() for char in value) for value in values):
        return None
    if not re.search(r"[A-Za-z]", label) or len(label) > 100:
        return None
    return label, values


def infer_columns(header_lines: list[str], width: int) -> list[str] | None:
    if width < 1 or not header_lines:
        return None
    if width == 1:
        header = header_lines[-1]
        match = re.search(r"(?:the |# of |number of )?number of instances|# of instances", header, re.I)
        return [match.group().strip() if match else header.strip()]

    for index in range(len(header_lines) - 1, 0, -1):
        metrics = re.findall(r"\(([A-Za-z][A-Za-z-]{1,9})\)", header_lines[index])
        if len(metrics) != width:
            continue
        groups = header_lines[index - 1].split()
        if len(groups) == width:
            return [f"{group}.{metric}" for group, metric in zip(groups, metrics)]
        if 2 <= len(groups) < width:
            # Conservative support for a common layout: single-metric groups
            # followed by one final group spanning the remaining metrics.
            return [
                f"{groups[position] if position < len(groups) - 1 else groups[-1]}.{metric}"
                for position, metric in enumerate(metrics)
            ]

    # Some benchmark tables repeat the same metric block beneath one heading
    # per model. Parentheses delimit model headings without relying on spacing.
    for index in range(len(header_lines) - 1, 0, -1):
        headings = re.findall(r"\S+\s*\([^)]*\)", header_lines[index - 1])
        if len(headings) < 2 or width % len(headings):
            continue
        metrics = header_lines[index].split()
        if len(metrics) < width:
            continue
        metrics = metrics[-width:]
        block_width = width // len(headings)
        block = metrics[:block_width]
        if not block or len(set(block)) != block_width:
            continue
        if any(metrics[start:start + block_width] != block
               for start in range(0, width, block_width)):
            continue
        return [f"{heading.strip()}.{metric}"
                for heading in headings for metric in block]

    # In a two-band QA/classifier header, F1 and Step belong to QA while
    # the remaining named classes share an explicitly stated accuracy unit.
    for index in range(len(header_lines) - 1, 0, -1):
        if not re.fullmatch(r"QA\s+Classifier\s*\(Accuracy\)",
                            header_lines[index - 1], re.I):
            continue
        labels = header_lines[index].split()
        if width < 4 or len(labels) < width or labels[-width:-width + 2] != ["F1", "Step"]:
            continue
        metrics = labels[-width:]
        if len(set(metrics)) != width or not all(re.fullmatch(r"[A-Za-z]+", label)
                                                for label in metrics[2:]):
            continue
        return ["QA.F1", "QA.Step"] + [f"{label}.acc" for label in metrics[2:]]

    for header in reversed(header_lines):
        header = header.strip()
        if width == 2:
            labelled = re.fullmatch(
                r"(?:Labels|Methods|Models)\s+(.+?\([^)]*\))\s+(.+?\([^)]*\))",
                header, re.I,
            )
            if labelled:
                return [labelled.group(1), labelled.group(2)]
        direct = header.split()
        if len(direct) == width:
            return direct
        if width == 2:
            match = re.search(r"\b(?:executing|execution|runtime|latency)\s+time\s*(?:\([^)]*\))?", header, re.I)
            if match and header[:match.start()].strip():
                return [header[:match.start()].strip(), header[match.start():].strip()]
    return None


def _parse_text_table(text: str, number: int) -> ParsedTable | None:
    """Read a caption-adjacent table from ordinary PDF text extraction."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    caption_pattern = re.compile(rf"^Table\s+{number}\s*:", re.I)
    positions = [index for index, line in enumerate(lines) if caption_pattern.match(line)]
    if len(positions) != 1:
        return None
    caption_index = positions[0]
    caption = lines[caption_index]
    preceding = parse_numeric_row(lines[caption_index - 1]) if caption_index else None
    if preceding is not None:
        cursor = caption_index - 1
        reversed_rows: list[tuple[str, list[str]]] = []
        while cursor >= 0:
            row = parse_numeric_row(lines[cursor])
            if row is None:
                break
            reversed_rows.append(row)
            cursor -= 1
        raw_rows = list(reversed(reversed_rows))
        header_lines = lines[max(0, cursor):cursor + 1]
        # Some tables place a one-word task label below the actual column
        # names (e.g. model names followed by "PopQA"). Include the immediately
        # preceding header line, but never search arbitrarily far into prose.
        if cursor > 0 and len(lines[cursor].split()) == 1:
            candidate = lines[cursor - 1].split()
            if len(candidate) == len(raw_rows[0][1]) and all(
                (token[0].isupper() or any(char.isdigit() for char in token))
                for token in candidate
            ):
                header_lines.insert(0, lines[cursor - 1])
        side = "before_caption"
    else:
        first_row = next(
            (index for index in range(caption_index + 1, min(len(lines), caption_index + 22))
             if parse_numeric_row(lines[index]) is not None),
            None,
        )
        if first_row is None:
            return None
        header_lines = lines[caption_index + 1:first_row]
        raw_rows = []
        nonrow_streak = 0
        for line in lines[first_row:first_row + 65]:
            if re.match(r"^Table\s+\d+\s*:", line, re.I):
                break
            row = parse_numeric_row(line)
            if row is None:
                nonrow_streak += 1
                if nonrow_streak >= 2:
                    break
                continue
            nonrow_streak = 0
            raw_rows.append(row)
        side = "after_caption"

    if not raw_rows or not header_lines:
        return None
    widths = Counter(len(values) for _, values in raw_rows)
    width = min(key for key, count in widths.items() if count == max(widths.values()))
    columns = infer_columns(header_lines, width)
    if columns is None or len(set(columns)) != len(columns):
        return None
    rows = [(label, values) for label, values in raw_rows if len(values) == width]
    # A lone apparent numeric row next to a caption is often a prompt example,
    # algorithm line, or stray sentence. Prefer a safe fallback over claiming
    # that such text is a machine-readable numeric table.
    if len(rows) < 2 or len(rows) < len(raw_rows) * 0.8:
        return None
    return ParsedTable(number, caption, side, columns, rows)


def _layout_segments(line: str) -> list[str]:
    """Keep single spaces inside labels; layout gaps separate PDF columns."""
    return [segment.strip() for segment in re.split(r" {2,}", line.strip()) if segment.strip()]


def _parse_layout_table(layout_text: str, number: int) -> ParsedTable | None:
    """Conservatively recover a single caption-before-table layout grid."""
    lines = [line for line in layout_text.splitlines() if line.strip()]
    caption_pattern = re.compile(rf"^\s*Table\s+{number}\s*:", re.I)
    captions = [index for index, line in enumerate(lines) if caption_pattern.match(line)]
    if len(captions) != 1:
        return None
    caption_index = captions[0]
    for header_index in range(caption_index + 1, min(len(lines) - 2, caption_index + 23)):
        columns = _layout_segments(lines[header_index])
        if len(columns) < 2 or len(set(columns)) != len(columns):
            continue
        if any(len(column) > 50 or not re.search(r"[A-Za-z]", column)
               or CELL_PATTERN.fullmatch(column) for column in columns):
            continue
        rows: list[tuple[str, list[str]]] = []
        for line in lines[header_index + 1:header_index + 66]:
            cells = _layout_segments(line)
            if len(cells) != len(columns) + 1:
                break
            label, values = cells[0], cells[1:]
            if (len(label) > 100 or not re.search(r"[A-Za-z]", label)
                    or not all(CELL_PATTERN.fullmatch(value) for value in values)
                    or not any(any(char.isdigit() for char in value) for value in values)):
                break
            rows.append((label, values))
        if len(rows) >= 2:
            return ParsedTable(number, lines[caption_index].strip(), "after_caption",
                               columns, rows)
    return None


def parse_numbered_table(text_or_page: str | object, number: int) -> ParsedTable | None:
    """Use ordinary text first, then layout gaps if a PDF page is available.

    Neither path receives the question, reference values, or a gold page. A
    string-only caller retains the original conservative behaviour.
    """
    if isinstance(number, bool) or not isinstance(number, int) or number < 1:
        raise ValueError("Table number must be a positive integer.")
    if isinstance(text_or_page, str):
        return _parse_text_table(text_or_page, number)
    if not hasattr(text_or_page, "extract_text"):
        raise TypeError("Expected PDF page or extracted text.")
    table = _parse_text_table(text_or_page.extract_text() or "", number)
    if table is not None:
        return table
    return _parse_layout_table(
        text_or_page.extract_text(extraction_mode="layout") or "", number,
    )


def render_structured_table(table: ParsedTable) -> str:
    lines = [
        table.caption,
        "Extracted columns: " + "; ".join(table.columns) + ".",
        "An unlisted row-column pair is not supported by this extracted evidence.",
        "Rows:",
    ]
    parent = ""
    for label, values in table.rows:
        clean_label = re.sub(r"(\d+)\s+B\b", r"\1B", label)
        clean_label = re.sub(r"\s+-\s*", "-", clean_label)
        is_child = re.match(r"(?:w/o\.?|only)\s+", clean_label, re.I) is not None
        if is_child and parent:
            display_label = f"{parent} > {clean_label}"
        else:
            display_label = clean_label
            if not is_child:
                parent = clean_label
        fields = "; ".join(f"{column}={value}" for column, value in zip(table.columns, values))
        lines.append(f"{display_label}: {fields}.")
    return "\n".join(lines)


def structured_sources(
    question: str,
    base: list[dict[str, Any]],
    reader: PdfReader,
    *,
    max_words: int = 1000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    match = TABLE_QUERY_PATTERN.search(question)
    if match is None:
        return [source.copy() for source in base], {"status": "no_explicit_table"}
    number = int(match.group(1))
    selected_pages = list(dict.fromkeys(source["page_number"] for source in base))
    found: list[tuple[int, ParsedTable, str]] = []
    for page_number in selected_pages:
        if not 1 <= page_number <= len(reader.pages):
            continue
        table = parse_numbered_table(reader.pages[page_number - 1], number)
        if table is None:
            continue
        rendered = render_structured_table(table)
        found.append((page_number, table, rendered))
    if len(found) != 1:
        return [source.copy() for source in base], {"status": "not_unambiguously_parsed"}
    page_number, table, rendered = found[0]
    if len(rendered.split()) > max_words:
        return [source.copy() for source in base], {"status": "word_cap_exceeded"}
    source = {"page_number": page_number, "chunk_index": 0, "text": rendered}
    return [source], {
        "status": "structured",
        "table_number": number,
        "page_number": page_number,
        "caption_side": table.caption_side,
        "columns": table.columns,
        "row_count": len(table.rows),
        "table_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
    }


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
    parser.add_argument("--max-table-words", type=int, default=1000)
    parser.add_argument("--evidence-only", action="store_true")
    parser.add_argument("--json-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repeats < 1 or args.max_table_words < 1 or args.num_ctx < 1 or args.temperature < 0:
        raise ValueError("Repeats, table word cap, and context length must be positive; temperature nonnegative.")
    if not args.evidence_only and args.json_output is None:
        raise ValueError("--json-output is required for a generation A/B run.")
    output = args.json_output.expanduser().resolve() if args.json_output else None
    if output is not None and output.exists() and not args.evidence_only:
        raise FileExistsError(f"Output already exists: {output}")
    pdf = args.pdf.expanduser().resolve()
    cases_path = args.cases.expanduser().resolve()
    evidence_report = args.evidence_report.expanduser().resolve()
    cases, fixed = load_experiment_evidence(
        pdf, cases_path, evidence_report, args.model, args.evidence_strategy, 0, 1200,
    )
    reader = PdfReader(pdf)
    evidence: dict[str, dict[str, list[dict[str, Any]]]] = {}
    extraction: dict[str, dict[str, Any]] = {}
    for case in cases:
        base = fixed[case.case_id][BASE]
        structured, info = structured_sources(
            case.question, base, reader, max_words=args.max_table_words,
        )
        evidence[case.case_id] = {BASE: base, STRUCTURED: structured}
        extraction[case.case_id] = info
    if args.evidence_only:
        for case in cases:
            info = extraction[case.case_id]
            print(json.dumps({
                "case_id": case.case_id,
                "base_words": word_count(evidence[case.case_id][BASE]),
                "structured_words": word_count(evidence[case.case_id][STRUCTURED]),
                **info,
            }, ensure_ascii=False))
        return

    generator = OllamaGenerator(
        model=args.model, host=args.host, num_ctx=args.num_ctx, temperature=args.temperature,
    )
    records: list[dict[str, Any]] = []
    print(f"Comparing {len(cases)} cases x {args.repeats} repeats x 2 evidence variants.", flush=True)
    for repeat_index in range(args.repeats):
        for case_index, case in enumerate(cases):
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
                    "context_sha256": hashlib.sha256(build_context(sources).encode("utf-8")).hexdigest(),
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    "extraction": extraction[case.case_id],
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
        "prompt_variant": "current_same_prompt_both_variants",
        "num_ctx": args.num_ctx,
        "temperature": args.temperature,
        "repeats": args.repeats,
        "max_table_words": args.max_table_words,
        "extraction_rule": (
            "Only explicit Table N and pages in saved Top 3; caption-adjacent numeric rows; "
            "conservative column inference; fallback to original Top 3 on uncertainty; "
            "no gold table_reference, answer, or supporting-page metadata used."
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
