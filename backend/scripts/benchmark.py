"""
Benchmark: what each agent adds (ablation) and how long each takes.
Database only: no web, no models (the stored observations are re-scored).

    python scripts/benchmark.py

1. Ablation. Every assessed benchmark place is re-scored with the evidence
   of more and more agents: map tags only -> + web text (text model) ->
   + photos (photo model) -> + visitor reports. For each step: how many
   places get enough evidence for a score, how many features are settled
   (present or absent), the mean confidence, and how many scores moved.
2. Speed. The LangGraph trace of each latest assessment: seconds per agent.

Writes data/benchmark_report.json and .md (shown in the app's How it works).
"""

import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents.contracts import Observation, ScoringInput
from app.agents.scoring import score_location
from app.database import SessionLocal
from app.models import Location
from app.services import assessment as assessment_service
from app.services.seeding import DEFAULT_FILE, load_entries

DATA = Path(__file__).resolve().parents[1] / "data"
STEPS = [("Map tags only (OpenStreetMap)", {"osm"}),
         ("+ web text (text model)", {"osm", "text"}),
         ("+ photos (photo model)", {"osm", "text", "image"}),
         ("+ visitor reports", {"osm", "text", "image", "user"})]


def settled(scoring) -> int:
    return sum(1 for f in scoring.features if f.status in ("detected", "not_detected"))


def main() -> int:
    entries = load_entries(DEFAULT_FILE)
    reports = []
    with SessionLocal() as db:
        for e in entries:
            loc = db.query(Location).filter(Location.osm_ref == e.osm_ref).first() if e.osm_ref else None
            row = assessment_service.latest_assessment(db, loc.id) if loc else None
            if row is not None:
                reports.append((e.key, row.report))
    if not reports:
        sys.exit("No assessed benchmark places: run scripts/seed.py first.")

    ablation, previous = [], None
    for label, sources in STEPS:
        scores, confs, evidenced, features = [], [], 0, []
        for _, rep in reports:
            obs = [Observation(**o) for o in rep.get("observations", []) if o["source"] in sources]
            out = score_location(ScoringInput(location_id="bench", category="", observations=obs))
            scores.append(out.overall_score)
            confs.append(out.confidence_score)
            evidenced += out.evidence_level != "insufficient"
            features.append(settled(out))
        moved = None if previous is None else sum(abs(a - b) >= 1 for a, b in zip(scores, previous))
        ablation.append({"step": label, "places_with_a_score": evidenced, "places": len(reports),
                         "mean_confidence": round(statistics.mean(confs), 1),
                         "features_settled_per_place": round(statistics.mean(features), 2),
                         "scores_moved": moved})
        previous = scores

    timings: dict[str, list[float]] = {}
    for _, rep in reports:
        for step in rep.get("trace") or []:
            if step.get("status") == "ok":
                timings.setdefault(step["agent"], []).append(step["seconds"])
    speed = [{"agent": a, "runs": len(t), "median_s": round(statistics.median(t), 2), "max_s": round(max(t), 2)}
             for a, t in timings.items()]

    report = {"places": len(reports), "ablation": ablation, "speed": speed,
              "note": "Re-scored from the stored observations of each place's latest assessment. Evidence "
                      "retrieval time is near 0 when an assessment reused stored evidence."}
    (DATA / "benchmark_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    md = [f"# Benchmark: {len(reports)} benchmark places", "", "## What each agent adds (ablation)", "",
          "| Evidence used | Places with a score | Features settled per place | Mean confidence | Scores moved |",
          "|---|---|---|---|---|"]
    for a in ablation:
        md.append(f"| {a['step']} | {a['places_with_a_score']}/{a['places']} | {a['features_settled_per_place']} | "
                  f"{a['mean_confidence']}% | {'-' if a['scores_moved'] is None else a['scores_moved']} |")
    md += ["", "## Speed per agent (seconds)", "", "| Agent | Runs | Median | Max |", "|---|---|---|---|"]
    md += [f"| {s['agent']} | {s['runs']} | {s['median_s']} | {s['max_s']} |" for s in speed]
    md += ["", report["note"]]
    (DATA / "benchmark_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nWritten to {DATA / 'benchmark_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
