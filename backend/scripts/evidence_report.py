"""
Evidence coverage of the benchmark places, source by source (Step 1 gate).
Needs internet; no database, no Gemini. About 30 s per place.

    python scripts/evidence_report.py                    # all 20 places
    python scripts/evidence_report.py --only ruby_hall,sassoon

For every place in data/pune_locations.json it runs the evidence agent and
prints one row: what each source returned. Everything that was collected is
also saved, raw and readable, to data/evidence_runs/<date-time>/<key>.json
(git-ignored), so "2 web texts, 0 findings" can always be checked by eye.

It also shows which places OpenStreetMap links to an official website
(tags website / contact:website / url) or to Wikidata: that decides how the
next evidence source (official websites) will find each place's site.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents.contracts import WebEvidenceInput
from app.agents.web_evidence import fetch_web_evidence, lookup_object
from app.services.seeding import DEFAULT_FILE, load_entries

RUNS_DIR = Path(__file__).resolve().parents[1] / "data" / "evidence_runs"
WEBSITE_KEYS = ("website", "contact:website", "url", "operator:website", "brand:website")


def short_status(status: str) -> str:
    if status.startswith("unavailable"):
        return "FAILED"
    return "nothing" if status.startswith("ok:") else "ok"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="comma-separated keys")
    args = parser.parse_args()
    entries = load_entries(DEFAULT_FILE)
    if args.only:
        keep = set(args.only.split(","))
        entries = [e for e in entries if e.key in keep]

    run_dir = RUNS_DIR / datetime.now().strftime("%Y%m%d-%H%M")
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'KEY':15} {'OSM ACC':>7} {'WEBSITE':28} {'WIKIDATA':10} {'TEXTS':>5} {'SEARCH':8} {'PHOTOS':>6}")
    totals = {"acc_tags": 0, "website": 0, "texts": 0, "photos": 0}
    for entry in entries:
        if not entry.osm_ref:
            print(f"{entry.key:15} not pinned: run scripts/preflight.py first")
            continue
        try:
            obj = lookup_object(entry.osm_ref) or {}
            tags = obj.get("extratags") or {}
            website = next((tags[k] for k in WEBSITE_KEYS if tags.get(k)), "")
            out = fetch_web_evidence(WebEvidenceInput(
                location_id=f"bench_{entry.key}", location_name=entry.name,
                latitude=float(obj.get("lat", 0) or 0), longitude=float(obj.get("lon", 0) or 0),
                osm_ref=entry.osm_ref))
        except Exception as e:
            print(f"{entry.key:15} ERROR {type(e).__name__}: {e}")
            continue

        record = {
            "key": entry.key, "name": entry.name, "category": entry.category, "osm_ref": entry.osm_ref,
            "all_osm_tags": tags, "website": website, "wikidata": tags.get("wikidata", ""),
            "evidence": out.model_dump(),
        }
        (run_dir / f"{entry.key}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

        domain = website.split("//")[-1].split("/")[0][:28] if website else "-"
        search = short_status(out.source_status.get("web_text", "unavailable"))
        print(f"{entry.key:15} {len(out.osm_tags):>7} {domain:28} {tags.get('wikidata', '-'):10} "
              f"{len(out.text_snippets):>5} {search:8} {len(out.image_urls):>6}")
        totals["acc_tags"] += bool(out.osm_tags)
        totals["website"] += bool(website)
        totals["texts"] += bool(out.text_snippets)
        totals["photos"] += bool(out.image_urls)

    n = len(entries)
    print(f"\nPlaces with: OSM accessibility tags {totals['acc_tags']}/{n}, a website in OSM {totals['website']}/{n}, "
          f"web texts {totals['texts']}/{n}, photos {totals['photos']}/{n}")
    print(f"Raw evidence saved in {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
