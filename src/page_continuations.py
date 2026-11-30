"""Experimental cross-page prose recovery for text PDFs."""

from collections import Counter
from pathlib import Path
import re

from pypdf import PdfReader

from src.document_sections import exclude_bibliography
from src.evidence_selector import word_count


CAPTION = re.compile(r"^(?:figure|fig\.|table|algorithm)\s+\d+\b", re.I)
SENTENCE_START = re.compile(r'(?<=[.!?])\s+(?=[A-Z]|\d+(?:\.\d+)*\s+[A-Z])')
SENTENCE_END = re.compile(r'[.!?]["”’)\]]*$')
SIDE_WORDS = 110


def _read_layout(pdf_path: Path) -> list[dict]:
    layouts = []
    for number, page in enumerate(PdfReader(pdf_path).pages, start=1):
        bottom = float(page.mediabox.bottom)
        height = float(page.mediabox.height)
        runs = []

        def collect(text, cm, tm, font, font_size):
            lines = text.strip().splitlines()
            if len(lines) != 1 or len(lines[0].split()) < 4:
                return
            # Match these runs back to pypdf's plain text. Nested figure text
            # can report coordinates outside the page's coordinate space.
            y = cm[1] * tm[4] + cm[3] * tm[5] + cm[5] - bottom
            if 0.05 * height <= y <= 0.94 * height:
                size = round(abs(cm[3] * font_size), 1)
                runs.append((" ".join(lines[0].split()), y, size))

        raw = page.extract_text(visitor_text=collect) or ""
        layouts.append({"page_number": number, "text": raw, "height": height, "runs": runs})
    return layouts


def _body_lines(page: dict, body_size: float) -> list[tuple[int, float]]:
    lines = [" ".join(line.split()) for line in page["text"].splitlines()]
    locations = {}
    for fragment, y, size in page["runs"]:
        if abs(size - body_size) > 0.35:
            continue
        matches = [i for i, line in enumerate(lines) if fragment in line]
        if len(matches) == 1:
            locations.setdefault(matches[0], y)
    return sorted(locations.items())


def _tail(lines: list[str], end: int) -> str:
    text = " ".join(" ".join(lines[:end + 1]).split())
    starts = [0, *(m.end() for m in SENTENCE_START.finditer(text))]
    return next((text[i:] for i in starts if len(text[i:].split()) <= SIDE_WORDS), "")


def _head(lines: list[str], start: int, end: int) -> str:
    text = " ".join(" ".join(lines[start:end + 1]).split())
    stops = [m.start() for m in SENTENCE_START.finditer(text)]
    if SENTENCE_END.search(text):
        stops.append(len(text))
    return next((text[:i] for i in reversed(stops) if len(text[:i].split()) <= SIDE_WORDS), "")


def find_page_continuations(layouts: list[dict]) -> list[list[dict]]:
    """Find likely sentence continuations, keeping the original page of each side."""
    fonts = Counter()
    for page in layouts:
        for fragment, _, size in page["runs"]:
            fonts[size] += len(fragment)
    if not fonts:
        return []
    size = fonts.most_common(1)[0][0]
    if size <= 0:
        return []
    filtered = exclude_bibliography(layouts)
    boundaries = []
    for page, clean in zip(layouts, filtered):
        lines = page["text"].splitlines()
        body = _body_lines(page, size) if lines == clean["text"].splitlines() else []
        if not body:
            boundaries.append(("", ""))
            continue

        start, start_y = body[0]
        end, end_y = body[-1]
        if CAPTION.match(lines[start].strip()):
            # Captions can share the body font. A paragraph gap identifies
            # the first new block after the caption.
            after_caption = next(
                ((index, y) for (_, previous_y), (index, y) in zip(body, body[1:])
                 if previous_y - y > 1.45 * size), None,
            )
            start, start_y = after_caption if after_caption else (end + 1, 0)

        head = ""
        if start_y >= page["height"] / 2 and re.match(r"^[a-z]", lines[start].lstrip()):
            head = _head(lines, start, end)
        tail = ""
        if end_y <= page["height"] / 3 and not SENTENCE_END.search(lines[end].strip()):
            tail = _tail(lines, end)
        boundaries.append((head, tail))

    continuations = []
    for index, ((_, left), (right, _)) in enumerate(zip(boundaries, boundaries[1:])):
        page = layouts[index]["page_number"]
        if left and right and layouts[index + 1]["page_number"] == page + 1:
            continuations.append([
                {"page_number": page, "text": left},
                {"page_number": page + 1, "text": right},
            ])
    return continuations


def extract_page_continuations(pdf_path: Path) -> list[list[dict]]:
    return find_page_continuations(_read_layout(pdf_path))


def supplement_with_continuation(
    question: str, baseline: list[dict], bridges: list[list[dict]], ranker,
) -> list[dict]:
    """Keep Top 3 and admit one reconstructed passage when its rank warrants it."""
    base = baseline[:3]
    hit_pages = {source["page_number"] for source in base}
    candidates = [
        {"page_number": parts[0]["page_number"], "chunk_index": -index,
         "text": " ".join(part["text"] for part in parts), "parts": parts}
        for index, parts in enumerate(bridges, start=1)
        if any(part["page_number"] in hit_pages for part in parts)
    ]
    if not candidates:
        return baseline
    ranked = ranker.rerank(question, [*base, *candidates])
    bridge = next((item for item in ranked[:3] if "parts" in item), None)
    if bridge is None:
        return baseline

    # The joined text is only a ranking input. The model receives two distinct
    # source passages, so neither half inherits the other half's page number.
    parts = [{**part, "chunk_index": bridge["chunk_index"]} for part in bridge["parts"]]
    budget = min(600, 1200 - word_count(base))
    if word_count(parts) > budget:
        return baseline
    extras = []
    for source in [*parts, *baseline[3:]]:
        count = word_count([source])
        if count <= budget:
            extras.append(source)
            budget -= count
    return [*base, *extras]
