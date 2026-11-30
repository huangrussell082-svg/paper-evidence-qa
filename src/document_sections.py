"""Remove recognizable bibliography sections before line structure is lost."""
from __future__ import annotations

import re

NUMBER_PREFIX = re.compile(r"^\s*\d+(?:\.\d+)*[.)]?\s+")
LETTERED_APPENDIX = re.compile(r"^A[.)]?\s+[A-Z][A-Za-z0-9 /():;+\-\u2013\u2014]{2,95}$")


def heading_key(line: str) -> str:
    """Keep trailing numbers so a contents entry is not a bibliography heading."""
    line = NUMBER_PREFIX.sub("", line.strip())
    return re.sub(r"\s+", "", line).rstrip(":").casefold()


def appendix_heading(line: str) -> bool:
    line = NUMBER_PREFIX.sub("", line.strip())
    key = heading_key(line)
    return (
        key in {"appendix", "appendices", "supplementarymaterial", "supplementarymaterials"}
        or bool(re.match(r"^(?:Appendix|Appendices|Supplementary Material)\s+[A-Z](?:[.:\s]|$)", line, re.I))
        or bool(LETTERED_APPENDIX.fullmatch(line))
    )


def exclude_bibliography(pages: list[dict]) -> list[dict]:
    """Keep physical pages and appendix text; do not mutate extracted pages.

    Exact standalone headings are required. This is a heuristic for text PDFs,
    not a full layout parser. Text before an appendix heading on a transition
    page remains excluded while bibliography state is active.
    """
    output = []
    in_bibliography = False
    for page in pages:
        lines = page["text"].splitlines()
        contents_page = any(heading_key(line) in {"contents", "tableofcontents"} for line in lines)
        kept = []
        for line in lines:
            if not contents_page and heading_key(line) in {"references", "bibliography", "workscited"}:
                in_bibliography = True
                continue
            if in_bibliography and appendix_heading(line):
                in_bibliography = False
            if not in_bibliography:
                kept.append(line)
        output.append({**page, "text": "\n".join(kept)})
    return output
