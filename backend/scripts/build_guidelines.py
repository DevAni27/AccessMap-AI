"""
Build the guideline corpus used by the RAG Verification agent.

    pip install pymupdf          # only needed for this script
    python scripts/build_guidelines.py [path/to/harmonised_guidelines_2021.pdf]

Reads the Harmonised Guidelines & Standards for Universal Accessibility in
India 2021 (MoHUA; download: https://divyangjan.depwd.gov.in/upload/uploadfiles/2262.pdf)
and writes data/guidelines/hg2021_clauses.json: one entry per numbered
clause ("3.10.2 Gradient"), with its section, title, printed page and text.
The PDF itself (66 MB) is not committed; the JSON is.

How the PDF is read (it is a two-column InDesign layout):
  * Text comes as positioned blocks. Running headers (top) and the page
    number (bottom) are taken out; the printed page number is kept.
  * Body blocks are read left column then right column, top to bottom.
    Full-width blocks (tables, figures) and blocks level with them are
    appended after the columns, so a table never splits a sentence.
  * A line "<number><TAB><Title>" (e.g. "3.10.2<TAB>Gradient") starts a
    new clause, even in the middle of a block. Long clauses are split into parts of at most MAX_CHARS
    at sentence/list boundaries ("3.10.2", "3.10.2#2", ...).
  * Only chapters 3-6 are used (external elements, internal elements,
    signage, building typologies): the normative part of the document.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDF = ROOT / "data" / "guidelines" / "harmonised_guidelines_2021.pdf"
OUT = ROOT / "data" / "guidelines" / "hg2021_clauses.json"

CHAPTERS = {"3", "4", "5", "6"}
MAX_CHARS = 1500
MIN_CHARS = 60
HEADER_ZONE = 65          # points from the top
FOOTER_ZONE = 70          # points from the bottom

# A clause heading is "<number><TAB or 2+ spaces><Title>" at the start of a line, the
# title possibly on the next line. Inside a block it can be surrounded by
# body text, so blocks are split at every heading found.
_HEADING = re.compile(r"(?m)^[ \t]*(\d{1,2}(?:\.\d{1,2}){1,2})(?: *\t| {2,})[ \t]*\n?[ \t]*([A-Z(][^\n\t]{1,80})")
_PAGE_NO = re.compile(r"^\d{1,3}$")


def clean(text: str) -> str:
    text = text.replace("\t", " ").replace("­", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)          # hyphenated line breaks
    return " ".join(text.split())


_FIGURE_START = re.compile(r"^\s*(Fig(ure)?\.?\s|Fig [a-z][:.]|Image \d|Photo Credits?)", re.IGNORECASE)


def _is_figure_text(text: str, page_has_table: bool) -> bool:
    if _FIGURE_START.match(text):
        return True
    chars = [c for c in text if not c.isspace()]
    letters = sum(c.isalpha() for c in chars)
    return bool(chars) and letters / len(chars) < 0.5 and not page_has_table


def page_blocks(page):
    """(printed page number or None, blocks in reading order as clean strings)"""
    width, height = page.rect.width, page.rect.height
    printed = None
    body = []
    for x0, y0, x1, y1, text, _, kind in page.get_text("blocks"):
        if kind != 0 or not text.strip():
            continue
        t = clean(text)
        if y1 > height - FOOTER_ZONE and _PAGE_NO.match(t):
            printed = int(t)
            continue
        if y1 < HEADER_ZONE + 15:                         # running header
            continue
        body.append((x0, y0, x1, y1, text))

    # Drawings carry dimension labels ("300 min. 600 900-1000") that read as
    # numbers but belong to no sentence; they would "ground" invented numbers
    # in the RAG check. Mostly-numeric blocks are kept only on pages with a
    # table (whose values are real requirements, e.g. Table 3.4 gradients).
    has_table = any(re.match(r"\s*Table \d+\.\d+", b[4]) for b in body)
    body = [b for b in body if not _is_figure_text(b[4], has_table)]

    wide = [b for b in body if b[2] - b[0] > width * 0.55]
    regions = [(b[1] - 25, b[3] + 5) for b in wide]

    def in_region(b):
        return any(top <= b[1] <= bottom for top, bottom in regions)

    columns = [b for b in body if b not in wide and not in_region(b)]
    extras = [b for b in body if b in wide or in_region(b)]
    columns.sort(key=lambda b: (0 if b[0] < width / 2 else 1, b[1], b[0]))
    extras.sort(key=lambda b: (b[1], b[0]))
    return printed, [b[4] for b in columns + extras]


def split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    parts, current = [], ""
    # break before numbered list items or after sentence ends
    pieces = re.split(r"(?<=[.;:])\s+(?=(?:\d{1,2}\.|[a-z]\)|[A-Z]))", text)
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > MAX_CHARS:
            parts.append(current)
            current = piece
        else:
            current = f"{current} {piece}".strip()
    if current:
        parts.append(current)
    return parts


def build(pdf_path: Path) -> list[dict]:
    import pymupdf

    doc = pymupdf.open(pdf_path)
    clauses: list[dict] = []
    section_titles: dict[str, str] = {}
    current: dict | None = None

    def close():
        if current and len(current["text"]) >= MIN_CHARS:
            for k, part in enumerate(split_long(current["text"]), 1):
                clauses.append({**current, "id": current["id"] if k == 1 else f"{current['id']}#{k}", "text": part})

    for page in doc:
        printed, blocks = page_blocks(page)
        for block in blocks:
            position = 0
            for m in _HEADING.finditer(block):
                if current is not None:
                    current["text"] = f"{current['text']} {clean(block[position:m.start()])}".strip()
                position = m.end()
                if m.group(1).split(".")[0] not in CHAPTERS:   # a chapter we do not index: stop collecting
                    close()
                    current = None
                    continue
                number, title = m.group(1), clean(m.group(2))
                parts = number.split(".")
                section = ".".join(parts[:2])
                if len(parts) == 2:
                    section_titles[section] = title
                full_title = title if len(parts) == 2 else f"{section_titles.get(section, '')} - {title}".strip(" -")
                close()
                current = {"id": number, "section": section, "title": full_title, "page": printed, "text": ""}
            if current is not None:
                current["text"] = f"{current['text']} {clean(block[position:])}".strip()
    close()

    # the PDF numbers a few clauses twice (e.g. two "3.10.6"): keep both, the second as "3.10.6b"
    seen: dict[str, str] = {}
    for c in clauses:
        base, _, part = c["id"].partition("#")
        if part == "":
            if base in seen:
                suffix = "b"
                while base + suffix in seen.values():
                    suffix = chr(ord(suffix) + 1)
                seen[base] = base + suffix
            else:
                seen[base] = base
        c["id"] = seen[base] + (f"#{part}" if part else "")
    return clauses


if __name__ == "__main__":
    pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PDF
    if not pdf.exists():
        sys.exit(f"PDF not found: {pdf}\nDownload it from https://divyangjan.depwd.gov.in/upload/uploadfiles/2262.pdf")
    result = build(pdf)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    sections = sorted({c["section"] for c in result}, key=lambda s: [int(x) for x in s.split(".")])
    print(f"{len(result)} clauses from {len(sections)} sections -> {OUT}")
