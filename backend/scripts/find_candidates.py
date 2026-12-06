"""
Find the right OpenStreetMap object for curated places that preflight could
not resolve (no database, no Gemini; ~1 s per query).

    python scripts/find_candidates.py                 # the built-in list below
    python scripts/find_candidates.py "Kayani Bakery" "Sassoon Hospital"

Prints Nominatim's top candidates inside Pune for several wordings of each
place, so the right object (and its OSM ref) can be pinned in
data/pune_locations.json.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests

from app.agents.location_resolution import NOMINATIM_URL, PUNE_VIEWBOX, _build_osm_ref
from app.http_utils import USER_AGENT, nominatim_throttle

WORDINGS = {
    "sassoon": ["Sassoon General Hospital", "Sassoon Hospital", "Sassoon", "B. J. Medical College"],
    "seasons": ["Seasons Mall", "Seasons Mall Magarpatta", "Season Mall Hadapsar"],
    "vaishali": ["Vaishali", "Hotel Vaishali", "Vaishali Restaurant", "Vaishali Fergusson College Road"],
    "goodluck": ["Cafe Good Luck", "Good Luck Cafe", "Goodluck Cafe Deccan"],
    "kayani": ["Kayani Bakery", "Kayani", "Kayani Bakery East Street"],
    "coep": ["College of Engineering Pune", "COEP", "COEP Technological University", "College of Engineering Shivajinagar"],
    "symbiosis": ["Symbiosis International University", "Symbiosis Viman Nagar", "Symbiosis", "Symbiosis Institute"],
    "tourist (replacement for Sinhagad)": ["Dagadusheth Halwai Ganapati Temple", "Pataleshwar Cave Temple",
                                            "Parvati Hill Temple", "Lal Mahal", "Pune Okayama Friendship Garden"],
}
UNBOUNDED = ["Sinhagad Fort"]     # outside the Pune box: shown for information


def search(query: str, bounded: bool) -> list[dict]:
    nominatim_throttle.wait()
    params = {"q": query, "format": "jsonv2", "limit": 5}
    if bounded:
        params.update(viewbox=PUNE_VIEWBOX, bounded=1)
    r = requests.get(NOMINATIM_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=15)
    r.raise_for_status()
    return r.json()


def show(query: str, bounded: bool = True) -> None:
    try:
        results = search(query, bounded)
    except requests.RequestException as e:
        print(f"  {query!r}: FAILED {type(e).__name__}")
        return
    where = "" if bounded else " (no Pune box)"
    print(f"  {query!r}{where}: {len(results)} result(s)")
    for r in results:
        name = (r.get("name") or r["display_name"].split(",")[0])[:40]
        print(f"      {_build_osm_ref(r) or '-':13} {r.get('category')}={r.get('type'):<16} {name:40} "
              f"{r['lat'][:7]},{r['lon'][:7]}  {r['display_name'][len(name):][:50]}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for q in sys.argv[1:]:
            show(q)
        sys.exit(0)
    for key, queries in WORDINGS.items():
        print(f"\n== {key}")
        for q in queries:
            show(q)
    print("\n== outside the Pune box")
    for q in UNBOUNDED:
        show(q, bounded=False)
