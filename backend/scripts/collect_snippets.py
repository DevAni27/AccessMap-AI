"""
More training sentences, fast (text model round 4): web-search snippets for
places the discovery agent stored but never assessed.

Snippets are where the hard "is this about THIS place?" cases live (listing
pages, other branches of a chain, "hotels near X"), and they are cheap: only
the search, no pages, no photos, no models. The search is the live
pipeline's own (same queries, same relevance filter), so the sentences look
exactly like what the text model reads in production. Benchmark places are
never touched (they are the test set), and nothing is written to the
database.

    python scripts/collect_snippets.py                 # up to 120 places, 4 searches in parallel
    python scripts/collect_snippets.py --limit 60

Appends to data/text_dataset/sentences_round2.jsonl (deduplicated); label,
then import_labels.py and train_text_model.py.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents import web_evidence as we
from app.database import SessionLocal
from app.ml.text_dataset import MAX_CHARS, MIN_CHARS, SentenceItem, _clean, _item_id, item_dict
from app.models import Evidence, Location
from app.services.seeding import DEFAULT_FILE, load_entries

DATA = Path(__file__).resolve().parents[1] / "data" / "text_dataset"
OUT = DATA / "sentences_round2.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=120, help="places to search")
    ap.add_argument("--attempts", type=int, default=3, help="search wordings per place (the live pipeline: up to 6)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    benchmark = {e.osm_ref for e in load_entries(DEFAULT_FILE)}
    labelled = set()
    for name in ("sentences.jsonl", "sentences_round2.jsonl"):
        path = DATA / name
        if path.exists():
            labelled |= {json.loads(x)["text"].casefold() for x in path.read_text(encoding="utf-8").splitlines() if x}
    with SessionLocal() as db:
        with_evidence = {r[0] for r in db.query(Evidence.location_id).distinct()}
        places = [(l.id, l.osm_ref, l.name, l.category) for l in db.query(Location).order_by(Location.created_at).all()
                  if l.osm_ref not in benchmark and l.id not in with_evidence][:args.limit]
    print(f"searching {len(places)} stored places that were never assessed ...")

    def search(place):
        _, _, name, _ = place
        try:
            snippets, _urls, status = we.search_text_results([we._clean_name(name) or name], max_attempts=args.attempts)
        except Exception as e:                       # one failed place must not stop the rest
            return place, [], f"failed: {type(e).__name__}"
        return place, snippets, status

    t0 = time.time()
    items, found_in = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for (loc_id, osm_ref, name, category), snippets, status in pool.map(search, places):
            new = 0
            for text in snippets:
                text = _clean(text)
                if not MIN_CHARS <= len(text) <= MAX_CHARS or text.casefold() in labelled:
                    continue
                labelled.add(text.casefold())
                items.append(SentenceItem(id=_item_id(osm_ref or loc_id, text), split="train",
                                          place_key=f"disc_{osm_ref or loc_id}", place_name=name, category=category,
                                          source="search snippet", url="", context="", text=text,
                                          mentions_access=False))
                new += 1
            found_in += bool(new)
            print(f"  {name[:45]:45} {new} new  ({status[:60]})")
    with open(OUT, "a", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(item_dict(it), ensure_ascii=False) + "\n")
    print(f"\n{len(items)} new snippets from {found_in} places appended to {OUT.name} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
