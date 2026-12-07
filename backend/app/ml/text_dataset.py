"""
The labelled sentence dataset for the text model (Step 2).

Sentences come from the raw evidence dumps written by
scripts/evidence_report.py (one JSON per place). Each sentence is labelled
by a person with:

    about     Y / N   does it describe THIS place (not a nearby lodge, not a
                      list of other restaurants, not a news item about policy)?
    features  per feature: P (present), A (absent), blank (not stated)

Places from data/pune_locations.json are the TEST split (the benchmark);
the extra places found by scripts/discover_places.py are the TRAIN split.
A place is never in both, so the reported accuracy is on unseen places.

Pure functions; the scripts do the file and network work.
"""

import csv
import hashlib
import io
import random
import re
from dataclasses import asdict, dataclass

from app.features import FEATURES

# Short column names for the labelling sheet, in sheet order.
SHEET_COLUMNS = {
    "accessible_entrance": "ENTRANCE",
    "stairs": "STAIRS",
    "ramp": "RAMP",
    "lift_or_elevator_sign": "LIFT",
    "handrail": "HANDRAIL",
    "accessible_toilet_sign": "TOILET",
    "accessible_parking_sign": "PARKING",
    "pathway_obstruction": "OBSTRUCTION",
    "accessible_internal_movement": "INSIDE",
    "accessible_seating": "SEATING",
}
assert set(SHEET_COLUMNS) == set(FEATURES)
VALUE_TO_LABEL = {"P": "present", "A": "absent", "": "not_stated"}
LABEL_TO_VALUE = {v: k for k, v in VALUE_TO_LABEL.items()}

# Broad on purpose: candidates for labelling, not findings. Lift/parking/
# toilet/steps without "wheelchair" still matter (a lift IS ramp_or_lift).
CANDIDATE_WORDS = re.compile(
    r"\b(wheel ?chairs?|ramps?|lifts?|elevators?|escalators?|disabled|disability|divyang|handicap(ped)?|"
    r"differently[- ]abled|specially[- ]abled|physically (challenged|handicapped)|step[- ]free|barrier[- ]free|"
    r"accessib(le|ility)|stairs?|staircases?|steps|handrails?|grab ?bars?|toilets?|washrooms?|restrooms?|"
    r"parking|drop[- ]off|entrances?|gates?|footpaths?|walkways?|pathways?|corridors?|floors?|seating|seats?|"
    r"braille|tactile)\b",
    re.IGNORECASE,
)
MAX_PER_PLACE = 30
NEGATIVES_PER_PLACE = 2
MIN_CHARS, MAX_CHARS = 20, 450


@dataclass
class SentenceItem:
    id: str
    split: str          # "train" | "test"
    place_key: str
    place_name: str
    category: str
    source: str         # "search snippet" | "result page" | "official website"
    url: str
    context: str        # page heading / title the sentence appeared under
    text: str
    mentions_access: bool


def _item_id(place_key: str, text: str) -> str:
    return hashlib.sha1(f"{place_key}|{text}".encode()).hexdigest()[:10]


def _clean(text: str) -> str:
    return " ".join(str(text or "").split())


def sentences_from_dump(dump: dict, split: str, rng: random.Random) -> list[SentenceItem]:
    """Candidate sentences of one place: everything that mentions a
    candidate word (accessibility first), capped, plus a few random
    sentences without one, so the model also sees ordinary text."""
    key, name, category = dump["key"], dump["name"], dump.get("category", "")
    raw: list[tuple[str, str, str, str, bool]] = []          # source, url, context, text, flagged
    evidence = dump.get("evidence") or {}
    for s in evidence.get("text_snippets", []):
        raw.append(("search snippet", "", "", s, False))
    for e in (dump.get("result_pages") or {}).get("excerpts", []):
        raw.append(("result page", e.get("url", ""), e.get("heading", ""), e.get("text", ""),
                    bool(e.get("mentions_access"))))
    for s in (dump.get("official_website") or {}).get("sentences", []):
        raw.append(("official website", s.get("url", ""), "", s.get("text", ""), bool(s.get("mentions_access"))))

    seen: set[str] = set()
    candidates, others = [], []
    for source, url, context, text, flagged in raw:
        text = _clean(text)
        if not MIN_CHARS <= len(text) <= MAX_CHARS or text.casefold() in seen:
            continue
        seen.add(text.casefold())
        item = SentenceItem(id=_item_id(key, text), split=split, place_key=key, place_name=name,
                            category=category, source=source, url=url, context=_clean(context)[:150],
                            text=text, mentions_access=flagged)
        (candidates if CANDIDATE_WORDS.search(text) else others).append(item)

    # strongest candidates first: flagged accessibility, then snippets/pages, then website
    order = {"search snippet": 0, "result page": 1, "official website": 2}
    candidates.sort(key=lambda i: (not i.mentions_access, order[i.source]))
    chosen = candidates[:MAX_PER_PLACE]
    chosen += rng.sample(others, min(NEGATIVES_PER_PLACE, len(others)))
    return chosen


def build_pool(dumps: list[tuple[dict, str]], seed: int = 7) -> list[SentenceItem]:
    """All places' candidates; a sentence that appears for two places (a
    shared listing page) is kept once, under the first place."""
    rng = random.Random(seed)
    pool, seen = [], set()
    for dump, split in dumps:
        for item in sentences_from_dump(dump, split, rng):
            if item.text.casefold() not in seen:
                seen.add(item.text.casefold())
                pool.append(item)
    return pool


# ── pre-labels (from a model) and the sheet ───────────────────────────────
def clean_prelabel(raw) -> dict:
    """A model's pre-label -> {"about": bool, "features": {key: present|absent}}.
    Unknown features / values are dropped; nothing counts if not about the place."""
    if not isinstance(raw, dict):
        return {"about": False, "features": {}}
    about = raw.get("about_place") is True
    features = {}
    for k, v in (raw.get("features") or {}).items() if isinstance(raw.get("features"), dict) else []:
        if k in FEATURES and v in ("present", "absent"):
            features[k] = v
    return {"about": about, "features": features if about else {}}


SHEET_HEADER = ["id", "split", "place", "source", "sentence", "context", "ABOUT"] + \
    list(SHEET_COLUMNS.values()) + ["url"]


def to_sheet(items: list[SentenceItem], prelabels: dict[str, dict]) -> str:
    """CSV text for the labelling sheet (pre-filled where a pre-label exists)."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(SHEET_HEADER)
    for it in items:
        pl = prelabels.get(it.id)
        about = "" if pl is None else ("Y" if pl["about"] else "N")
        feats = (pl or {}).get("features", {})
        w.writerow([it.id, it.split, it.place_name, it.source, it.text, it.context, about] +
                   [LABEL_TO_VALUE[feats.get(k, "not_stated")] for k in SHEET_COLUMNS] + [it.url])
    return buf.getvalue()


class SheetError(ValueError):
    pass


def read_sheet(text: str, require_all: bool = True) -> dict[str, dict]:
    """Labelling sheet -> {id: {"about": bool, "labels": {feature: present|absent|not_stated}}}.
    Raises SheetError listing every unreadable cell (row numbers as in Excel).
    With require_all=False (the optional TRAIN sheet) rows without an ABOUT
    value are skipped instead of reported: they simply stay unlabelled."""
    rows = list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))
    missing = [c for c in ("id", "ABOUT", *SHEET_COLUMNS.values()) if rows and c not in rows[0]]
    if missing:
        raise SheetError(f"columns missing from the sheet: {', '.join(missing)}")
    out, problems = {}, []
    for n, row in enumerate(rows, start=2):
        about = (row.get("ABOUT") or "").strip().upper()
        if about == "" and not require_all:
            continue
        if about not in ("Y", "N"):
            problems.append(f"row {n}: ABOUT must be Y or N, not {about!r}")
            continue
        labels = {}
        for key, col in SHEET_COLUMNS.items():
            value = (row.get(col) or "").strip().upper()
            if value not in VALUE_TO_LABEL:
                problems.append(f"row {n}: {col} must be P, A or empty, not {value!r}")
                value = ""
            labels[key] = VALUE_TO_LABEL[value] if about == "Y" else "not_stated"
        out[row["id"].strip()] = {"about": about == "Y", "labels": labels}
    if problems:
        raise SheetError("; ".join(problems[:20]) + (f" (and {len(problems) - 20} more)" if len(problems) > 20 else ""))
    return out


def item_dict(item: SentenceItem) -> dict:
    return asdict(item)
