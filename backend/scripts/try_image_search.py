"""
Preview the photos the web image search adds for each seeded place, and
why the other results were dropped. No database, no models: one image
search per place (cached for 7 days, so the real assessment reuses it).
With --run, the kept photos also go through the real photo agent (CLIP
scene check + our YOLOv8).

    python scripts/try_image_search.py --only ruby_hall,phoenix
    python scripts/try_image_search.py --run          # also run the photo agent
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents import web_evidence as we

PLACES = Path(__file__).resolve().parents[1] / "data" / "pune_locations.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated keys from data/pune_locations.json")
    ap.add_argument("--run", action="store_true", help="run the photo agent on the kept photos")
    args = ap.parse_args()
    places = json.loads(PLACES.read_text(encoding="utf-8"))
    if args.only:
        keys = set(args.only.split(","))
        places = [p for p in places if p["key"] in keys]

    total = 0
    for p in places:
        names = [we._clean_name(p["name"]) or p["name"]]
        try:
            kept, dropped = we.search_photos(names)
        except Exception as e:
            print(f"{p['key']:<16} search failed: {type(e).__name__}: {e}")
            continue
        total += len(kept)
        why = ", ".join(f"{n} {r}" for r, n in sorted(dropped.items(), key=lambda x: -x[1]))
        print(f"{p['key']:<16} kept {len(kept)}" + (f"  (dropped: {why})" if why else ""))
        for url in kept:
            print(f"{'':<18}{url[:110]}")
        if args.run and kept:
            from app.agents.contracts import ImageAnalysisInput
            from app.agents.image_analysis import analyze_images
            from app.agents.image_analysis import ImageAnalysisError
            try:
                out = analyze_images(ImageAnalysisInput(location_id=p["key"], location_name=p["name"], image_urls=kept))
            except ImageAnalysisError as e:
                print(f"{'':<18}  photo agent: {e}")
                continue
            for ph in out.photos:
                found = ", ".join(f"{d.label} {d.confidence:.0%}" for d in ph.detections) or "-"
                state = f"{ph.scene or '?'}: {found}" if ph.kept else f"rejected ({ph.reason})"
                print(f"{'':<18}  {state}")
    print(f"\n{total} photos from web image search across {len(places)} places")


if __name__ == "__main__":
    main()
