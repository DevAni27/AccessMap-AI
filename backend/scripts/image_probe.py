"""
Image-search probe: is an image-search evidence source worth building?
Needs internet; no database, no model, downloads NO images. ~1 min per place.

    python scripts/image_probe.py                       # all benchmark places
    python scripts/image_probe.py --only aga_khan,ruby_hall

For every benchmark place it runs a few image searches (the "Images tab"
equivalent, through the project's search module: Serper/Google images when
SERPER_API_KEY is set, else ddgs; answers are cached):
    "<name> Pune entrance" / "interior" / "wheelchair ramp" / "lift"
and sorts every distinct result into:
    WIKI     Wikimedia Commons: already covered by the Commons source
    BLOCKED  hosted on / taken from a site whose terms forbid automated
             access (Google, Justdial, Zomato, Tripadvisor, social networks, ...)
    USABLE   everything else (news, blogs, official sites, travel sites)
    NAMED    usable AND its title or page address names the place
             (the minimum before we would trust it shows this place)
    BIG      named AND at least 400 px on its shorter side (YOLO needs detail)

Only the counts matter for the decision; every result is also saved to
data/evidence_runs/<date-time>-images/<key>.json so examples can be checked by eye.
"""

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents.page_evidence import is_snippet_only, names_place
from app.search import provider_in_use
from app.search import search_images as _search_images
from app.services.seeding import DEFAULT_FILE, load_entries

RUNS_DIR = Path(__file__).resolve().parents[1] / "data" / "evidence_runs"
WORDINGS = ("entrance", "interior", "wheelchair ramp", "lift")
RESULTS_PER_QUERY = 25
MIN_SIDE = 400

# Image hosts (CDNs) of sites whose terms forbid automated access.
BLOCKED_IMAGE_HOSTS = (
    "googleusercontent.com", "ggpht.com", "gstatic.com", "google.com",
    "fbcdn.net", "facebook.com", "cdninstagram.com", "instagram.com",
    "jdmagicbox.com", "justdial.com", "zmtcdn.com", "zomato.com", "swiggy.com",
    "tripadvisor.com", "tacdn.com", "practo.com", "magicpin.in", "eazydiner.com",
    "pinimg.com", "pinterest.com", "x.com", "twimg.com", "ytimg.com", "youtube.com",
    "lybrate.com", "booking.com", "bstatic.com", "makemytrip.com", "mmtcdn.com", "agoda.net",
)
WIKI_HOSTS = ("wikimedia.org", "wikipedia.org")


def host(url: str) -> str:
    h = urlsplit(url or "").netloc.lower().split(":")[0]
    return h[4:] if h.startswith("www.") else h


def _on(h: str, domains) -> bool:
    return any(h == d or h.endswith("." + d) for d in domains)


def classify(result: dict, names: list[str]) -> str:
    image_host, page_url = host(result.get("image", "")), result.get("url", "")
    page_host = host(page_url)
    if _on(image_host, WIKI_HOSTS) or _on(page_host, WIKI_HOSTS):
        return "WIKI"
    if _on(image_host, BLOCKED_IMAGE_HOSTS) or is_snippet_only(page_url):
        return "BLOCKED"
    text = f"{result.get('title', '')} {unquote(page_url).replace('-', ' ').replace('_', ' ')}"
    if not names_place(text, names):
        return "USABLE"
    try:
        side = min(int(result.get("width") or 0), int(result.get("height") or 0))
    except ValueError:
        side = 0
    return "BIG" if side >= MIN_SIDE else "NAMED"


def search_images(query: str) -> list[dict]:
    return _search_images(query, max_results=RESULTS_PER_QUERY).results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="comma-separated keys")
    args = parser.parse_args()
    entries = load_entries(DEFAULT_FILE)
    if args.only:
        keep = set(args.only.split(","))
        entries = [e for e in entries if e.key in keep]

    print(f"Search provider: {provider_in_use()}\n")
    run_dir = RUNS_DIR / (datetime.now().strftime("%Y%m%d-%H%M") + "-images")
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'KEY':15} {'CATEGORY':18} {'TOTAL':>5} {'WIKI':>5} {'BLOCKED':>7} {'USABLE':>6} {'NAMED':>5} {'BIG':>4}"
          f"  SEARCHES  TOP BLOCKED HOSTS")
    grand = Counter()
    places_with_big = 0
    for entry in entries:
        names = [entry.name]
        seen: dict[str, dict] = {}
        failed = 0
        for wording in WORDINGS:
            try:
                for r in search_images(f"{entry.name} Pune {wording}"):
                    if r.get("image") and r["image"] not in seen:
                        r["query"] = wording
                        seen[r["image"]] = r
            except Exception as e:
                failed += 1
                print(f"  [{entry.key}] search '{wording}' failed: {type(e).__name__}")
        counts = Counter()
        blocked_hosts = Counter()
        for r in seen.values():
            label = classify(r, names)
            r["label"] = label
            counts[label] += 1
            if label == "BLOCKED":
                blocked_hosts[host(r["image"])] += 1
        usable = counts["USABLE"] + counts["NAMED"] + counts["BIG"]
        named = counts["NAMED"] + counts["BIG"]
        top = ", ".join(f"{h} {n}" for h, n in blocked_hosts.most_common(3))
        print(f"{entry.key:15} {entry.category:18} {len(seen):>5} {counts['WIKI']:>5} {counts['BLOCKED']:>7} "
              f"{usable:>6} {named:>5} {counts['BIG']:>4}  {len(WORDINGS) - failed}/{len(WORDINGS)}       {top}")
        for r in [r for r in seen.values() if r["label"] == "BIG"][:3]:
            print(f"{'':17} e.g. [{r['query']}] {r.get('title', '')[:60]}  ({host(r.get('url', ''))})")
        (run_dir / f"{entry.key}.json").write_text(
            json.dumps({"key": entry.key, "name": entry.name, "results": list(seen.values())},
                       indent=2, ensure_ascii=False), encoding="utf-8")
        grand.update(counts)
        grand["TOTAL"] += len(seen)
        places_with_big += bool(counts["BIG"])

    usable = grand["USABLE"] + grand["NAMED"] + grand["BIG"]
    print(f"\nAll places: {grand['TOTAL']} distinct images: {grand['WIKI']} Wikimedia, {grand['BLOCKED']} blocked, "
          f"{usable} usable, of which {grand['NAMED'] + grand['BIG']} name the place "
          f"({grand['BIG']} big enough for YOLO)")
    print(f"Places with at least one usable, named, big image: {places_with_big}/{len(entries)}")
    print(f"Results saved in {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
