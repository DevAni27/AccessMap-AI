"""
Run the Place Discovery agent around stored places (Step 5): finds every
same-category place OpenStreetMap knows nearby, stores them, assesses a few
new ones and prints the recommendations. Use it to warm up the demo; in the
app the same thing is the "Discover & assess" button.

    python scripts/discover_nearby.py --only ruby_hall,phoenix
    python scripts/discover_nearby.py --only coep --radius 2 --assess 2
    python scripts/discover_nearby.py                    # every seeded place (slow: ~3 min each)
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.database import SessionLocal
from app.models import Location
from app.services.errors import ServiceError
from app.services.recommendation import discover_alternatives
from app.services.seeding import DEFAULT_FILE, load_entries


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated keys from data/pune_locations.json")
    ap.add_argument("--radius", type=float, default=3.0, help="km (max 10)")
    ap.add_argument("--assess", type=int, default=3, help="new places to assess per place (max 5)")
    args = ap.parse_args()

    entries = load_entries(DEFAULT_FILE)
    if args.only:
        keep = set(args.only.split(","))
        entries = [e for e in entries if e.key in keep]
    db = SessionLocal()
    try:
        for e in entries:
            loc = db.query(Location).filter(Location.osm_ref == e.osm_ref).first()
            if loc is None:
                print(f"{e.key}: not stored yet - run scripts/seed.py --only {e.key} first")
                continue
            t0 = time.time()
            try:
                out = discover_alternatives(db, loc.id, args.radius, min(args.assess, 5))
            except ServiceError as err:
                print(f"{e.key}: FAILED {err.detail}")
                continue
            print(f"\n{loc.name} ({loc.category}): {out.found} nearby in OpenStreetMap within {out.radius_km:g} km, "
                  f"{out.stored_new} new (via {out.source or '-'}); assessed {len(out.assessed)} in {time.time() - t0:.0f} s")
            for p in out.assessed_places:
                score = f"{p.overall_score:5.1f}" if p.overall_score is not None else "  -  "
                print(f"   assessed: {p.name:40} {score}  ({p.evidence_level} evidence)")
            for f in out.failed:
                print(f"   not assessed: {f}")
            target = out.alternatives.target
            print(f"   this place: {target.overall_score if target.overall_score is not None else '-'}")
            for a in out.alternatives.alternatives:
                print(f"   -> {a.name:40} {a.overall_score:5.1f}  {a.distance_km:.1f} km  {'; '.join(a.reasons[:2])}")
            if not out.alternatives.alternatives:
                print(f"   {out.alternatives.note}")
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
