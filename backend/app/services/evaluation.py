"""
Evaluation of the stored assessments of the curated demo places.

Three questions, three kinds of numbers:
  1. Coverage: how much evidence could the system find? (evidence level per
     place, which sources worked, categories with evidence, findings,
     guideline explanations)
  2. Feature agreement with an independent reference: Google Maps'
     "Accessibility" attributes, copied by hand into data/manual_ratings.json
     (wheelchair-accessible entrance / parking / restroom / seating, lift).
     For every reference fact: did we reach a verdict (coverage), and was it
     the same one (accuracy)? A reference "yes" that we call "absent" is the
     worst error and is counted separately.
  3. Overall score vs a human 1-5 rating: MAE (rating mapped to 10/30/50/70/90)
     and Spearman rank correlation (does the system ORDER places like a human?).

Pure functions (testable without a database) + one function that reads rows.
"""

import re
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from app.features import DETECTED, NOT_DETECTED

RATINGS_FILE = Path(__file__).resolve().parents[2] / "data" / "manual_ratings.json"
RATINGS_SHEET = Path(__file__).resolve().parents[2] / "data" / "manual_ratings.csv"   # easier to fill in Excel
SHEET_COLUMNS = {"google_entrance": "accessible_entrance", "google_parking": "accessible_parking_sign",
                 "google_restroom": "accessible_toilet_sign", "google_seating": "accessible_seating",
                 "google_lift": "lift_or_elevator_sign"}
REFERENCE_FEATURES = ["accessible_entrance", "accessible_parking_sign", "accessible_toilet_sign",
                      "accessible_seating", "lift_or_elevator_sign"]
RATING_TO_SCORE = {1: 10.0, 2: 30.0, 3: 50.0, 4: 70.0, 5: 90.0}
LEVELS = ["insufficient", "low", "moderate", "high"]


@dataclass
class PlaceResult:
    key: str
    name: str
    category: str
    overall: float
    confidence: float
    level: str
    complete: bool
    sources: dict[str, str]
    feature_status: dict[str, str]          # feature -> detected / not_detected / uncertain / not_verified
    categories_assessed: int
    categories_total: int
    observations: int
    explanations: int
    image_observations: int


@dataclass
class Agreement:
    facts: int = 0               # reference facts (true/false) available
    verdicts: int = 0            # of those, how many we have a detected/not_detected verdict on
    agree: int = 0
    false_absent: int = 0        # reference yes, we said absent
    false_present: int = 0       # reference no, we said present
    rows: list[tuple[str, str, bool, str]] = field(default_factory=list)   # key, feature, reference, ours


def source_outcome(status: str) -> str:
    if status.startswith(("unavailable", "not searched")):
        return "failed"
    if re.match(r"ok: [1-9]\d* ", status):          # "ok: 6 photos naming the place" (image search)
        return "found evidence"
    return "found nothing" if status.startswith("ok:") else "found evidence"


def coverage(places: list[PlaceResult]) -> dict:
    n = len(places)
    if n == 0:
        return {"places": 0}
    levels = {lvl: sum(p.level == lvl for p in places) for lvl in LEVELS}
    sources: dict[str, dict[str, int]] = {}
    for p in places:
        for source, status in p.sources.items():
            sources.setdefault(source, {"found evidence": 0, "found nothing": 0, "failed": 0})
            sources[source][source_outcome(status)] += 1
    return {
        "places": n,
        "complete": sum(p.complete for p in places),
        "levels": levels,
        "sources": sources,
        "mean_confidence": sum(p.confidence for p in places) / n,
        "mean_categories_assessed": sum(p.categories_assessed for p in places) / n,
        "categories_total": places[0].categories_total,
        "mean_observations": sum(p.observations for p in places) / n,
        "mean_explanations": sum(p.explanations for p in places) / n,
        "places_with_image_findings": sum(p.image_observations > 0 for p in places),
    }


def feature_agreement(places: list[PlaceResult], reference: dict[str, dict[str, bool | None]]) -> Agreement:
    a = Agreement()
    for p in places:
        for feature, truth in (reference.get(p.key) or {}).items():
            if truth is None or feature not in REFERENCE_FEATURES:
                continue
            ours = p.feature_status.get(feature, "not_verified")
            a.facts += 1
            a.rows.append((p.key, feature, truth, ours))
            if ours not in (DETECTED, NOT_DETECTED):
                continue
            a.verdicts += 1
            said_present = ours == DETECTED
            if said_present == truth:
                a.agree += 1
            elif truth:
                a.false_absent += 1
            else:
                a.false_present += 1
    return a


def ranks(values: list[float]) -> list[float]:
    """Average ranks (ties share the mean rank), 1-based."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            result[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return result


def spearman(x: list[float], y: list[float]) -> float | None:
    """Pearson correlation of the ranks; None if undefined (n < 3 or no variation)."""
    if len(x) != len(y) or len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    vy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if vx == 0 or vy == 0:
        return None
    return cov / (vx * vy)


def score_agreement(places: list[PlaceResult], ratings: dict[str, int | None],
                    min_level: str = "insufficient") -> dict:
    floor = LEVELS.index(min_level)
    pairs = [(p.overall, RATING_TO_SCORE[ratings[p.key]], p.key) for p in places
             if ratings.get(p.key) in RATING_TO_SCORE and LEVELS.index(p.level) >= floor]
    if not pairs:
        return {"n": 0, "mae": None, "spearman": None, "pairs": []}
    ours, human = [p[0] for p in pairs], [p[1] for p in pairs]
    return {
        "n": len(pairs),
        "mae": sum(abs(o - h) for o, h in zip(ours, human)) / len(pairs),
        "spearman": spearman(ours, human),
        "pairs": pairs,
    }


def _yes_no(value: str) -> bool | None:
    v = (value or "").strip().lower()
    return True if v in ("y", "yes", "true", "1") else False if v in ("n", "no", "false", "0") else None


def read_sheet(text: str) -> tuple[dict[str, int | None], dict[str, dict[str, bool | None]]]:
    """data/manual_ratings.csv: key, name, google_entrance ... google_lift (Y / N / empty), overall_1to5, basis."""
    import csv
    import io
    overall, reference = {}, {}
    for row in csv.DictReader(io.StringIO(text.lstrip("\ufeff"))):
        key = (row.get("key") or "").strip()
        if not key:
            continue
        try:
            rating = int(float(row.get("overall_1to5") or ""))
        except ValueError:
            rating = None
        overall[key] = rating if rating in RATING_TO_SCORE else None
        reference[key] = {feature: _yes_no(row.get(col, "")) for col, feature in SHEET_COLUMNS.items()}
    return overall, reference


def load_ratings(path: Path = RATINGS_FILE, sheet: Path = RATINGS_SHEET
                 ) -> tuple[dict[str, int | None], dict[str, dict[str, bool | None]]]:
    """(overall 1-5 rating per key, Google Maps feature facts per key): from the
    CSV sheet if it exists (filled in Excel), else from the JSON file."""
    if sheet is not None and sheet.exists():
        raw = sheet.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252")
        return read_sheet(text)
    if not path.exists():
        return {}, {}
    data = json.loads(path.read_text(encoding="utf-8")).get("places", {})
    overall = {k: v.get("overall_1to5") for k, v in data.items()}
    reference = {k: v.get("google_maps", {}) for k, v in data.items()}
    return overall, reference


def collect(db, entries) -> list[PlaceResult]:
    """PlaceResult for every curated entry that has a stored assessment."""
    from app.models import Location
    from app.services.recommendation import latest_assessments

    results = []
    for entry in entries:
        location = db.query(Location).filter(Location.osm_ref == entry.osm_ref).first() if entry.osm_ref else None
        if location is None:
            continue
        row = latest_assessments(db, [location.id]).get(location.id)
        if row is None:
            continue
        report = row.report
        scoring = report["scoring"]
        results.append(PlaceResult(
            key=entry.key, name=location.name, category=location.category,
            overall=row.overall_score, confidence=row.confidence_score,
            level=scoring.get("evidence_level", "insufficient"), complete=row.complete,
            sources=report.get("evidence", {}).get("sources", {}),
            feature_status={f["feature"]: f["status"] for f in scoring.get("features", [])},
            categories_assessed=sum(1 for c in scoring.get("category_scores", []) if c.get("assessed")),
            categories_total=len(scoring.get("category_scores", [])),
            observations=len(report.get("observations", [])),
            explanations=len(report.get("explanations", [])),
            image_observations=sum(1 for o in report.get("observations", []) if o.get("source") == "image"),
        ))
    return results


def recommendation_quality(rows: list[dict]) -> dict:
    """rows: one per low-scoring place: {"key", "score", "alternatives": [{"score", "distance_km",
    "confidence", "same_category"}]}. The proposal's recommendation metrics."""
    n = len(rows)
    alts = [a for r in rows for a in r["alternatives"]]
    with_alt = sum(bool(r["alternatives"]) for r in rows)
    gains = [a["score"] - r["score"] for r in rows for a in r["alternatives"]]
    return {
        "low_score_places": n,
        "places_with_an_alternative": with_alt,
        "suggestions": len(alts),
        "share_better": (sum(g > 0 for g in gains) / len(gains)) if gains else None,
        "share_same_category": (sum(a["same_category"] for a in alts) / len(alts)) if alts else None,
        "mean_gain": (sum(gains) / len(gains)) if gains else None,
        "mean_distance_km": (sum(a["distance_km"] for a in alts) / len(alts)) if alts else None,
        "mean_confidence": (sum(a["confidence"] for a in alts) / len(alts)) if alts else None,
    }
