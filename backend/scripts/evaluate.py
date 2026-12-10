"""
Evaluation numbers for the presentation (database only, no network).

    python scripts/evaluate.py

Reads the stored assessments of the curated places (data/pune_locations.json)
and the hand-collected reference in data/manual_ratings.json, prints the
results and writes them to data/evaluation_report.md.

Fill data/manual_ratings.csv in Excel (about 2 minutes per place; it is
used instead of data/manual_ratings.json when it exists):
  * google_entrance / google_parking / google_restroom / google_seating /
    google_lift: Y, N or empty, from Google Maps -> About -> Accessibility.
  * overall_1to5 and basis: as below.

The same fields in data/manual_ratings.json:
  * google_maps: open the place in Google Maps -> "About" tab -> "Accessibility".
    For each attribute listed there write true (has it) or false (crossed out);
    leave null when Google does not list it.
  * overall_1to5: your own judgement of wheelchair accessibility from a visit,
    the photos and reviews (1 = very poor, 3 = mixed, 5 = excellent); null to skip.
"""

import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.database import SessionLocal
from app.services.evaluation import (
    RATINGS_FILE, RATINGS_SHEET, collect, coverage, feature_agreement, load_ratings, recommendation_quality,
    score_agreement,
)
from app.services.seeding import DEFAULT_FILE, load_entries

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "evaluation_report.md")
OUT_JSON = OUT.replace(".md", ".json")          # read by GET /about/evaluation (the app's How-it-works tab)
LOW_SCORE = 60.0


def recommendation_rows(db, entries, places) -> list[dict]:
    from app.models import Location
    from app.services.recommendation import find_alternatives
    rows = []
    for p in places:
        if p.overall >= LOW_SCORE:
            continue
        entry = next(e for e in entries if e.key == p.key)
        loc = db.query(Location).filter(Location.osm_ref == entry.osm_ref).first()
        alts = find_alternatives(db, loc.id, radius_km=5, limit=3).alternatives
        rows.append({"key": p.key, "score": p.overall, "alternatives": [
            {"score": a.overall_score, "distance_km": a.distance_km, "confidence": a.confidence_score or 0,
             "same_category": a.category == loc.category} for a in alts]})
    return rows


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "n/a"


def main() -> int:
    entries = load_entries(DEFAULT_FILE)
    with SessionLocal() as db:
        places = collect(db, entries)
        rec_rows = recommendation_rows(db, entries, places)
    if not places:
        print("No stored assessments for the curated places yet. Run scripts/seed.py first.")
        return 1
    overall, reference = load_ratings(RATINGS_FILE, RATINGS_SHEET)
    summary = {"generated": datetime.now().isoformat(timespec="minutes")}

    lines = [f"# AccessMap AI — evaluation ({datetime.now():%Y-%m-%d %H:%M})", ""]

    c = coverage(places)
    lines += ["## 1. Evidence coverage", "",
              f"- Places assessed: **{c['places']}** of {len(entries)} curated ({c['complete']} complete)",
              "- Evidence level: " + ", ".join(f"{k} {v}" for k, v in c["levels"].items()),
              f"- Mean confidence: **{c['mean_confidence']:.0f}/100**; categories with evidence: "
              f"**{c['mean_categories_assessed']:.1f} of {c['categories_total']}** per place",
              f"- Mean findings per place: {c['mean_observations']:.1f}; guideline explanations per place: "
              f"{c['mean_explanations']:.1f}; places with photo findings: {c['places_with_image_findings']}",
              "", "| Source | found evidence | found nothing | failed |", "|---|---|---|---|"]
    for source, counts in c["sources"].items():
        lines.append(f"| {source} | {counts['found evidence']} | {counts['found nothing']} | {counts['failed']} |")

    lines += ["", "| Place | Category | Score | Confidence | Evidence |", "|---|---|---|---|---|"]
    for p in sorted(places, key=lambda p: (p.category, -p.overall)):
        lines.append(f"| {p.name} | {p.category} | {p.overall:.0f} | {p.confidence:.0f} | {p.level} |")

    summary["coverage"] = {k: c[k] for k in ("places", "complete", "levels", "mean_confidence",
                                             "mean_categories_assessed", "categories_total")}
    a = feature_agreement(places, reference)
    summary["features"] = {"facts": a.facts, "verdicts": a.verdicts, "agree": a.agree,
                           "false_absent": a.false_absent, "false_present": a.false_present}
    lines += ["", "## 2. Feature agreement with Google Maps accessibility attributes", ""]
    if a.facts == 0:
        lines.append("_No reference facts yet: fill `google_maps` in data/manual_ratings.json._")
    else:
        lines += [f"- Reference facts: **{a.facts}**; we reached a verdict on **{a.verdicts}** ({pct(a.verdicts, a.facts)} coverage)",
                  f"- Accuracy where we reached a verdict: **{pct(a.agree, a.verdicts)}** ({a.agree}/{a.verdicts})",
                  f"- Reference \"yes\" that we called absent: **{a.false_absent}**; reference \"no\" we called present: {a.false_present}",
                  "", "| Place | Feature | Google Maps | AccessMap AI |", "|---|---|---|---|"]
        for key, feature, truth, ours in a.rows:
            lines.append(f"| {key} | {feature} | {'yes' if truth else 'no'} | {ours} |")

    lines += ["", "## 3. Overall score vs human rating (1-5 mapped to 10/30/50/70/90)", ""]
    for label, level in (("all rated places", "insufficient"), ("places with at least low evidence", "low")):
        s = score_agreement(places, overall, level)
        if s["n"] == 0:
            lines.append(f"- {label}: _no ratings yet (fill `overall_1to5`)_")
            continue
        rho = "n/a" if s["spearman"] is None else f"{s['spearman']:.2f}"
        lines.append(f"- {label} (n={s['n']}): MAE **{s['mae']:.1f}** points, Spearman rank correlation **{rho}**")
        summary.setdefault("scores", []).append({"label": label, "n": s["n"], "mae": s["mae"], "spearman": s["spearman"]})

    r = recommendation_quality(rec_rows)
    summary["recommendations"] = r
    lines += ["", f"## 4. Recommendations (places scoring below {LOW_SCORE:.0f}, alternatives within 5 km)", ""]
    if r["low_score_places"] == 0:
        lines.append("- No curated place scores below the threshold.")
    else:
        f = lambda v, fmt="{:.0%}": "n/a" if v is None else fmt.format(v)
        lines += [f"- Low-scoring places: **{r['low_score_places']}**; with at least one alternative: "
                  f"**{r['places_with_an_alternative']}** ({r['suggestions']} suggestions)",
                  f"- Suggestions with a better score: **{f(r['share_better'])}**; same category: {f(r['share_same_category'])}",
                  f"- Mean score gain: **{f(r['mean_gain'], '{:+.1f}')}** points; mean distance "
                  f"{f(r['mean_distance_km'], '{:.1f}')} km; mean confidence of suggestions {f(r['mean_confidence'], '{:.0f}')}"]

    text = "\n".join(lines) + "\n"
    print(text)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(f"(written to {OUT} and {OUT_JSON})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
