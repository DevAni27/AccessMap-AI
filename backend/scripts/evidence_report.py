"""
Evidence coverage of the benchmark places, source by source (Step 1 gate).
Needs internet; no database, no Gemini. About 30 s per place.

    python scripts/evidence_report.py                    # all 20 places
    python scripts/evidence_report.py --only ruby_hall,sassoon

For every place in data/pune_locations.json it runs the evidence agent and
prints one row: what each source returned. Everything that was collected is
also saved, raw and readable, to data/evidence_runs/<date-time>/<key>.json
(git-ignored), so "2 web texts, 0 findings" can always be checked by eye.

Result pages (Step 1c): the pages behind the relevant search results are
read in full (except sites whose terms forbid it): READ pages, sentences
ABOUT the place, of which ACC mention accessibility.

Official websites (Step 1c) are measured separately: WEBSITE says how the
site was found (osm / wikidata / search / none), then pages read, sentences,
sentences that mention accessibility, and photos found on those pages.

    python scripts/evidence_report.py --skip-search     # websites only (faster)
    python scripts/evidence_report.py --show-photos     # also list each place's Commons photos
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents.contracts import WebEvidenceInput
from app.agents.web_evidence import fetch_web_evidence, lookup_object
from app.agents.page_evidence import read_pages
from app.agents.website_evidence import collect_website_evidence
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
    parser.add_argument("--file", default=str(DEFAULT_FILE), help="places file (default: the 20 benchmark places)")
    parser.add_argument("--tag", default="", help="suffix for the run folder, e.g. 'training'")
    parser.add_argument("--show-photos", action="store_true", help="list the Commons photo file names")
    parser.add_argument("--skip-search", action="store_true",
                        help="only the official-website source (skips OSM-tag/search/Commons evidence)")
    args = parser.parse_args()
    entries = load_entries(Path(args.file))
    if args.only:
        keep = set(args.only.split(","))
        entries = [e for e in entries if e.key in keep]

    run_dir = RUNS_DIR / (datetime.now().strftime("%Y%m%d-%H%M") + (f"-{args.tag}" if args.tag else ""))
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'KEY':15} {'OSM ACC':>7} {'TEXTS':>5} {'SEARCH':7} {'COMMONS':>7} | {'READ':>4} {'ABOUT':>5} {'ACC':>4} | "
          f"{'WEBSITE':30} {'VIA':8} {'PAGES':>5} {'SENT':>5} {'ACCESS':>6} {'PHOTOS':>6}")
    totals = {"acc_tags": 0, "texts": 0, "photos": 0, "site": 0, "site_access": 0, "site_photos": 0,
              "pages": 0, "pages_access": 0}
    for entry in entries:
        if not entry.osm_ref:
            print(f"{entry.key:15} not pinned: run scripts/preflight.py first")
            continue
        try:
            obj = lookup_object(entry.osm_ref) or {}
            tags = obj.get("extratags") or {}
            website = next((tags[k] for k in WEBSITE_KEYS if tags.get(k)), "")
            out = None
            if not args.skip_search:
                out = fetch_web_evidence(WebEvidenceInput(
                    location_id=f"bench_{entry.key}", location_name=entry.name,
                    latitude=float(obj.get("lat", 0) or 0), longitude=float(obj.get("lon", 0) or 0),
                    osm_ref=entry.osm_ref), full_text=False)
            osm_name = (obj.get("namedetails") or {}).get("name", "")
            names = [entry.name] + ([osm_name] if osm_name and osm_name != entry.name else [])
            site = collect_website_evidence(tags, names)
            pages = read_pages(out.source_urls, names) if out else None
        except Exception as e:
            print(f"{entry.key:15} ERROR {type(e).__name__}: {e}")
            continue

        record = {
            "key": entry.key, "name": entry.name, "category": entry.category, "osm_ref": entry.osm_ref,
            "all_osm_tags": tags, "website": website, "wikidata": tags.get("wikidata", ""),
            "evidence": out.model_dump() if out else None,
            "official_website": site.to_dict(),
            "result_pages": pages.to_dict() if pages else None,
        }
        (run_dir / f"{entry.key}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

        if out:
            search = short_status(out.source_status.get("web_text", "unavailable"))
            left = f"{len(out.osm_tags):>7} {len(out.text_snippets):>5} {search:7} {len(out.image_urls):>7}"
            totals["acc_tags"] += bool(out.osm_tags)
            totals["texts"] += bool(out.text_snippets)
            totals["photos"] += bool(out.image_urls)
        else:
            left = f"{'-':>7} {'-':>5} {'-':7} {'-':>7}"
        if pages:
            page_access = sum(e.mentions_access for e in pages.excerpts)
            mid = f"{len(pages.pages_read):>4} {len(pages.excerpts):>5} {page_access:>4}"
            totals["pages"] += bool(pages.excerpts)
            totals["pages_access"] += bool(page_access)
        else:
            mid = f"{'-':>4} {'-':>5} {'-':>4}"
        domain = (site.website or "").split("//")[-1].split("/")[0][:30] or "-"
        if site.status.startswith("unavailable"):
            domain = ("FAILED " + domain)[:30]
        access = sum(x.mentions_access for x in site.sentences)
        print(f"{entry.key:15} {left} | {mid} | {domain:30} {site.found_via:8} {len(site.pages):>5} "
              f"{len(site.sentences):>5} {access:>6} {len(site.photos):>6}")
        if args.show_photos and out:
            print(f"{'':15} Commons: {out.source_status.get('images', '')}")
            for u in out.image_urls:
                print(f"{'':17} - {unquote(u.rsplit('/', 1)[-1])}")
        totals["site"] += bool(site.pages)
        totals["site_access"] += bool(access)
        totals["site_photos"] += bool(site.photos)

    n = len(entries)
    if not args.skip_search:
        print(f"\nBaseline sources - places with: OSM accessibility tags {totals['acc_tags']}/{n}, "
              f"web texts {totals['texts']}/{n}, Commons photos {totals['photos']}/{n}")
        print(f"Result pages     - places with: sentences about the place {totals['pages']}/{n}, "
              f"accessibility sentences {totals['pages_access']}/{n}")
    print(f"Official websites - places with: a site read {totals['site']}/{n}, "
          f"accessibility sentences {totals['site_access']}/{n}, photos {totals['site_photos']}/{n}")
    print(f"Raw evidence saved in {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
