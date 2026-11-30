"""Preserve simple displayed fractions from selectable PDF text."""

from dataclasses import dataclass
import re

from pypdf import PageObject


@dataclass(frozen=True)
class TextRun:
    x: float
    y: float
    text: str


def _point(matrix, x, y):
    a, b, c, d, e, f = matrix
    return x * a + y * c + e, x * b + y * d + f


def extract_text_and_fractions(page: PageObject) -> tuple[str, dict[str, str]]:
    """Read text and identify unambiguous occurrences of simple fractions.

    Match the text above and below a stroked bar to one contiguous span in
    extraction order. Skip stacked operators, uncertain spans and artwork.
    """
    runs: list[TextRun] = []
    bars: list[tuple[float, float, float]] = []
    path_segments = []
    max_width = float(page.mediabox.width) * 0.46

    def visit_text(text, matrix, text_matrix, _font, _size):
        stripped = text.strip()
        if stripped and "\n" not in stripped and "\r" not in stripped:
            x, y = _point(matrix, text_matrix[4], text_matrix[5])
            runs.append(TextRun(x, y, stripped))

    def visit_path(operator, operands, matrix, _text_matrix):
        if operator in (b"m", b"l"):
            x, y = map(float, operands)
            path_segments.append((operator, _point(matrix, x, y)))
        elif operator in (b"re", b"c", b"v", b"y", b"h"):
            path_segments.append((operator, None))
        elif operator in (b"S", b"s", b"f", b"F", b"f*", b"B", b"B*", b"b", b"b*", b"n"):
            if operator == b"S" and [name for name, _ in path_segments] == [b"m", b"l"]:
                (_, (x1, y1)), (_, (x2, y2)) = path_segments
                left, right = sorted((x1, x2))
                if abs(y1 - y2) < 0.1 and 10 <= right - left <= max_width:
                    bars.append((left, right, y1))
            path_segments.clear()

    original = page.extract_text(visitor_text=visit_text, visitor_operand_before=visit_path) or ""
    if not bars:
        return original, {}

    offsets = [index for index, character in enumerate(original) if not character.isspace()]
    compact = "".join(original[index] for index in offsets)
    matches = {}
    for left, right, y in bars:
        # Tolerances are in PDF points and cover ordinary single-line terms.
        nearby = [run for run in runs if left - 0.5 <= run.x <= right]
        numerator = "".join("".join(run.text.split()) for run in nearby if 0.8 <= run.y - y <= 12)
        denominator = "".join("".join(run.text.split()) for run in nearby if 2 <= y - run.y <= 14)
        if not numerator or not denominator:
            continue
        span = numerator + denominator
        start = compact.find(span)
        end = start + len(span)
        if start <= 0 or compact.find(span, start + 1) != -1:
            continue
        if compact[start - 1] not in "=+\u00d7\u22c5" and compact[end:end + 1] not in {">", "<", "\u2265", "\u2264"}:
            continue

        split = start + len(numerator)
        numerator_end = offsets[split - 1] + 1
        denominator_start = offsets[split]
        top = original[offsets[start]:numerator_end]
        bottom = original[denominator_start:offsets[end - 1] + 1].rstrip(" ,.;")
        gap = original[numerator_end:denominator_start]
        # pypdf can emit a space between runs on opposite sides of the bar.
        if not gap.isspace() or "\n" in top or "\n" in bottom:
            continue
        if not _simple_terms(top, bottom):
            continue

        source = " ".join(f"{top} {bottom}".split())
        replacement = f"({' '.join(top.split())})/({' '.join(bottom.split())})"
        matches[source] = replacement

    return original, matches


def _simple_terms(top: str, bottom: str) -> bool:
    # Require a function-like numerator and conservatively bound both terms.
    # This keeps paragraph lines and footnotes outside the parser's scope.
    return (
        bool(re.match(r"^[A-Za-z]+\s*\(", top))
        and bool(re.fullmatch(r"[\w ().+=\u2229\u222a\u2212\-]+", bottom))
        and all(len(term.split()) <= 16 and term.count("(") == term.count(")") for term in (top, bottom))
    )


def restore_fraction_notation(evidence: list[dict], fractions_by_page: dict[int, dict[str, str]]) -> list[dict]:
    """Render fractions in selected passages while retaining their page IDs."""
    if not fractions_by_page:
        return evidence
    rendered = []
    for passage in evidence:
        text = passage["text"]
        for source, replacement in fractions_by_page.get(passage["page_number"], {}).items():
            if text.count(source) == 1:
                text = text.replace(source, replacement, 1)
        rendered.append({**passage, "text": text} if text != passage["text"] else passage)
    return rendered
