"""
Why did a place's score change? Compares its latest assessment with the one
before (database only, no network, no models) and lists the findings that
were lost or gained. For each lost web-text finding it says whether the
sentence is still in the latest evidence (then the text model now rejects
it) or is gone from the evidence (the web pages changed or failed to load).

    python scripts/why_score.py --only goodluck,german_bakery,sppu
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.database import SessionLocal
from app.models import Assessment, Evidence, Location
from app.services.seeding import DEFAULT_FILE, load_entries


def key(o: dict) -> tuple:
    return (o["source"], o["feature"], o["status"], " ".join(o["evidence"].split())[:160])


def show(o: dict) -> str:
    text = " ".join(o["evidence"].split())
    return f"{o['source']:5} {o['feature']:28} {o['status']:12} {o['confidence']:.2f}  \"{text[:110]}\""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", required=True, help="comma-separated keys from data/pune_locations.json")
    args = ap.parse_args()
    wanted = set(args.only.split(","))
    entries = [e for e in load_entries(DEFAULT_FILE) if e.key in wanted]
    with SessionLocal() as db:
        for entry in entries:
            loc = db.query(Location).filter(Location.osm_ref == entry.osm_ref).first()
            if loc is None:
                print(f"\n{entry.key}: not stored")
                continue
            rows = (db.query(Assessment).filter(Assessment.location_id == loc.id)
                      .order_by(Assessment.created_at.desc(), Assessment.id.desc()).limit(2).all())
            if not rows:
                print(f"\n{entry.key}: never assessed")
                continue
            new = rows[0]
            old = rows[1] if len(rows) > 1 else None
            head = f"{old.overall_score:.1f} -> " if old else ""
            print(f"\n=== {entry.key} ({loc.name}): {head}{new.overall_score:.1f}  "
                  f"(confidence {new.confidence_score:.1f}, pipeline {new.report.get('pipeline_version', '?')})")
            ev = (db.query(Evidence).filter(Evidence.location_id == loc.id)
                    .order_by(Evidence.created_at.desc(), Evidence.id.desc()).first())
            if ev is not None:
                print(f"  latest evidence {ev.created_at:%d %b %H:%M}: {len(ev.text_snippets or [])} snippets, "
                      f"{len(ev.sentences or [])} sentences, {len(ev.osm_tags or [])} OSM tags, "
                      f"{len(ev.image_urls or [])} photos")
                for source, status in (ev.source_status or {}).items():
                    print(f"    {source:13} {str(status)[:150]}")
            texts = {" ".join(t.split()) for t in (ev.text_snippets or [])} if ev else set()
            texts |= {" ".join(str(s.get("text", "")).split()) for s in (ev.sentences or [])} if ev else set()

            now = {key(o): o for o in new.report.get("observations", [])}
            before = {key(o): o for o in old.report.get("observations", [])} if old else {}
            lost = [o for k, o in before.items() if k not in now]
            gained = [o for k, o in now.items() if k not in before]
            kept = [o for k, o in now.items() if k in before]
            print(f"  findings: {len(kept)} kept, {len(lost)} lost, {len(gained)} new")
            for o in lost:
                where = ""
                if o["source"] == "text":
                    sentence = " ".join(o["evidence"].split())
                    where = ("  <- still in the evidence: the text model now rejects it"
                             if any(sentence[:80] in t for t in texts) else "  <- no longer in the evidence")
                print(f"   - {show(o)}{where}")
            for o in gained:
                print(f"   + {show(o)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
