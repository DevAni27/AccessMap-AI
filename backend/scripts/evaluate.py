"""
Evaluation numbers for the presentation (database only, no network).

    python scripts/evaluate.py

Reads the stored assessments of the curated places (data/pune_locations.json)
and the hand-collected reference in data/manual_ratings.json, prints the
results and writes them to data/evaluation_report.md.

Filling data/manual_ratings.json (about 2 minutes per place):
  * google_maps: open the place in Google Maps -> "About" tab -> "Accessibility".
    For each attribute listed there write true (has it) or false (crossed out);
    leave null when Google does not list it.
  * overall_1to5: your own judgement of wheelchair accessibility from a visit,
    the photos and reviews (1 = very poor, 3 = mixed, 5 = excellent); null to skip.
"""

import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.database import SessionLocal
from app.services.evaluation import (
    RATINGS_FILE, collect, coverage, feature_agreement, load_ratings, score_agreement,
)
from app.services.seeding import DEFAULT_FILE, load_entries

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "evaluation_report.md")


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "n/a"


def main() -> int:
    entries = load_entries(DEFAULT_FILE)
    with SessionLocal() as db:
        places = collect(db, entries)
    if not places:
        print("No stored assessments for the curated places yet. Run scripts/seed.py first.")
        return 1
    overall, reference = load_ratings(RATINGS_FILE)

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

    a = feature_agreement(places, reference)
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

    text = "\n".join(lines) + "\n"
    print(text)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"(written to {OUT})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
