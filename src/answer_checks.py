"""Check percentile availability and page references in paper answers."""
from __future__ import annotations

from decimal import Decimal
import re

from src.prompt_builder import INSUFFICIENT_EVIDENCE_MESSAGE

PAGE_REFERENCE_PATTERN = re.compile(r"\bPage\s+(\d+)\b", re.IGNORECASE)
BRACKET_PATTERN = re.compile(r"\[[^\[\]]*\]")
VALID_CITATION_PATTERN = re.compile(r"\[Page [1-9][0-9]*\]")
SYMBOL_LABEL = r"(?:parameter|variable|symbol|coefficient|probability|hyperparameter|weight)s?"
SYMBOL_BEFORE = re.compile(r"\b" + SYMBOL_LABEL + r"\s+(?:named\s+)?[`$\"' ]*$", re.IGNORECASE)
SYMBOL_AFTER = re.compile(r"^[`$\"' ]*\s*" + SYMBOL_LABEL + r"\b", re.IGNORECASE)
PERCENTILE_CONTEXT = re.compile(
    r"\b(?:percentiles?|quantiles?|latenc(?:y|ies)|delays?|response[\s-]+times?)\b",
    re.IGNORECASE,
)
PERCENTILE = re.compile(
    r"\b(?:p\s*(?P<short>\d{1,2}(?:\.\d+)?)|"
    r"(?P<long>\d{1,2}(?:\.\d+)?)(?:st|nd|rd|th)?[\s-]+percentile)\b",
    re.IGNORECASE,
)


def percentile_markers(text: str) -> set[str]:
    result = set()
    for match in PERCENTILE.finditer(text):
        value = Decimal(match.group("short") or match.group("long"))
        if 0 < value < 100:
            result.add(format(value.normalize(), "f"))
    return result


def requested_percentiles(query: str) -> set[str]:
    """Disambiguate percentile shorthand from clearly named math parameters.

    Bare lower-tail symbols such as p2 need statistical wording. Common
    upper-tail shorthand (p50/p95/p99) remains guarded unless explicitly
    labelled as a parameter. This is a narrow English heuristic.
    """
    result = set()
    statistical_context = PERCENTILE_CONTEXT.search(query) is not None
    for match in PERCENTILE.finditer(query):
        value = Decimal(match.group("short") or match.group("long"))
        if not 0 < value < 100:
            continue
        if match.group("short") is not None:
            if (SYMBOL_BEFORE.search(query[:match.start()])
                    or SYMBOL_AFTER.search(query[match.end():])):
                continue
            if value < 50 and not statistical_context:
                continue
        result.add(format(value.normalize(), "f"))
    return result


def check_percentile_evidence(query: str, sources: list[dict]) -> dict:
    """Require requested named percentiles somewhere in actual source text.

    Alternate spellings such as p95 and 95th percentile are equivalent.
    This does not prove that a present percentile belongs to the requested
    model, measurement, row or unit; those still require semantic review.
    """
    requested = requested_percentiles(query)
    supplied = " ".join(source["text"] for source in sources)
    available = percentile_markers(supplied)
    if re.search(r"\bmedian\b", supplied, re.IGNORECASE):
        available.add("50")
    missing = sorted(requested - available, key=Decimal)
    return {
        "blocked": bool(missing),
        "missing_percentiles": ["p" + value for value in missing],
        "rule": "contextual_percentile_marker_required_v2",
    }


def has_refusal_after_text(answer: str) -> bool:
    """Detect other text followed by the standard refusal on its own line."""
    prefix, _, final_line = answer.strip().rpartition("\n")
    return bool(prefix.strip()) and final_line.strip() == INSUFFICIENT_EVIDENCE_MESSAGE


def citation_format_details(answer: str) -> tuple[bool, list[str]]:
    """Check exact [Page N] syntax, including references outside brackets.

    Broad page parsing remains separate so malformed references can still
    be checked against the supplied evidence pages. Neither check proves
    that a claim is supported by the passage.
    """
    brackets = [match for match in BRACKET_PATTERN.finditer(answer)
                if PAGE_REFERENCE_PATTERN.search(match.group())]
    invalid = [match.group() for match in brackets
               if VALID_CITATION_PATTERN.fullmatch(match.group()) is None]
    for match in PAGE_REFERENCE_PATTERN.finditer(answer):
        if not any(bracket.start() <= match.start() < bracket.end() for bracket in brackets):
            invalid.append(match.group())
    return bool(brackets) and not invalid, invalid


def extract_cited_pages(answer: str) -> list[int]:
    """Return distinct page references in the order they appear."""
    return list(dict.fromkeys(int(page) for page in PAGE_REFERENCE_PATTERN.findall(answer)))
