"""
Find extra Pune places to TRAIN the text model on (Step 2).
Needs internet (OpenStreetMap / Nominatim); no database.

    python scripts/discover_places.py                  # 10 per category -> data/training_places.json
    python scripts/discover_places.py --per-category 6

The 20 benchmark places stay the TEST set: the model must never see their
sentences while training, or its accuracy would be inflated. So training
sentences come from other places, found here by category searches on
OpenStreetMap ("hospitals in Pune", "restaurants in Pune", ...). Benchmark
places and objects without a proper name are skipped. The output has the
same format as data/pune_locations.json, so evidence_report.py can collect
its evidence:

    python scripts/evidence_report.py --file data/training_places.json --tag training
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests

from app.agents.location_resolution import CATEGORY_MAP, NOMINATIM_URL, PUNE_VIEWBOX, _build_osm_ref
from app.http_utils import USER_AGENT, nominatim_throttle
from app.services.seeding import DEFAULT_FILE, load_entries

OUT = Path(__file__).resolve().parents[1] / "data" / "training_places.json"
PHRASES = {
    "hospital": ["hospitals in Pune", "hospital Pune", "clinics in Pune"],
    "mall": ["shopping malls in Pune", "mall Pune", "shopping centre Pune"],
    "restaurant": ["restaurants in Pune", "cafes in Pune", "restaurant Pune"],
    "college": ["colleges in Pune", "universities in Pune", "college Pune"],
    "tourist_attraction": ["tourist attractions in Pune", "museums in Pune", "attraction Pune"],
}


def search(phrase: str) -> list[dict]:
    nominatim_throttle.wait()
    r = requests.get(NOMINATIM_URL, params={"q": phrase, "format": "jsonv2", "limit": 40,
                                            "viewbox": PUNE_VIEWBOX, "bounded": 1},
                     headers={"User-Agent": USER_AGENT}, timeout=20)
    r.raise_for_status()
    return r.json()


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:30]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-category", type=int, default=10)
    args = parser.parse_args()

    benchmark = load_entries(DEFAULT_FILE)
    taken_refs = {e.osm_ref for e in benchmark if e.osm_ref}
    taken_names = {e.name.lower() for e in benchmark}
    out, keys = [], set()
    for category, phrases in PHRASES.items():
        found = 0
        for phrase in phrases:
            if found >= args.per_category:
                break
            try:
                results = search(phrase)
            except requests.RequestException as e:
                print(f"  '{phrase}' failed: {type(e).__name__}")
                continue
            for r in results:
                if found >= args.per_category:
                    break
                ref = _build_osm_ref(r)
                name = (r.get("name") or "").strip()
                mapped = CATEGORY_MAP.get((r.get("category"), r.get("type")))
                if (not ref or ref in taken_refs or len(name) < 4 or name.lower() in taken_names
                        or mapped != category):
                    continue
                key = f"train_{slug(name)}"
                if key in keys:
                    continue
                keys.add(key)
                taken_refs.add(ref)
                taken_names.add(name.lower())
                out.append({"key": key, "name": name, "category": category,
                            "query": f"{name} Pune", "osm_ref": ref})
                found += 1
        print(f"{category:20} {found} places")

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n{len(out)} training places written to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
