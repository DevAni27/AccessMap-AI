"""
Text model round 2, step 1: export NEW sentences to label (Step 2b).

Takes the evidence the live pipeline stored for places that are NOT among
the 20 benchmark places (the places the discovery agent found and assessed),
keeps the sentences that use an accessibility word and are not labelled yet,
and writes them for labelling. The benchmark places stay out on purpose: they
are the test set, and a sentence of theirs must never be trained on.

    python scripts/export_round2.py
        -> data/text_dataset/sentences_round2.jsonl   (one sentence per line, with place, source, URL)

Then the sentences are labelled into data/text_dataset/labelled_train_round2.csv,
and: python scripts/import_labels.py  ->  python scripts/train_text_model.py
"""

import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.database import SessionLocal
from app.ml.text_dataset import CANDIDATE_WORDS, MAX_CHARS, MIN_CHARS, SentenceItem, _clean, _item_id, item_dict
from app.models import Evidence, Location
from app.services.seeding import DEFAULT_FILE, load_entries

DATA = Path(__file__).resolve().parents[1] / "data" / "text_dataset"
OUT = DATA / "sentences_round2.jsonl"
MAX_PER_PLACE = 40
NEGATIVES_PER_PLACE = 3


def main() -> int:
    benchmark = {e.osm_ref for e in load_entries(DEFAULT_FILE)}
    labelled = set()
    for name in ("sentences.jsonl", "sentences_round2.jsonl"):
        path = DATA / name
        if path.exists():
            labelled |= {json.loads(x)["text"].casefold() for x in path.read_text(encoding="utf-8").splitlines() if x}
    rng = random.Random(5)
    items: list[SentenceItem] = []
    places = 0
    with SessionLocal() as db:
        for loc in db.query(Location).order_by(Location.created_at).all():
            if loc.osm_ref in benchmark:
                continue
            ev = (db.query(Evidence).filter(Evidence.location_id == loc.id)
                  .order_by(Evidence.created_at.desc(), Evidence.id.desc()).first())
            if ev is None:
                continue
            raw = [("search snippet", "", "", t) for t in (ev.text_snippets or [])]
            raw += [(s.get("source", ""), s.get("url", ""), s.get("context", ""), s.get("text", "")) for s in (ev.sentences or [])]
            seen, cands, others = set(), [], []
            for source, url, ctx, text in raw:
                text = _clean(text)
                key = text.casefold()
                if not MIN_CHARS <= len(text) <= MAX_CHARS or key in labelled or key in seen:
                    continue
                seen.add(key)
                item = SentenceItem(id=_item_id(loc.osm_ref or loc.id, text), split="train",
                                    place_key=f"disc_{loc.osm_ref or loc.id}", place_name=loc.name,
                                    category=loc.category, source=source, url=url, context=_clean(ctx)[:150],
                                    text=text, mentions_access=False)
                (cands if CANDIDATE_WORDS.search(text) else others).append(item)
            chosen = cands[:MAX_PER_PLACE] + rng.sample(others, min(NEGATIVES_PER_PLACE, len(others)))
            if chosen:
                places += 1
                items += chosen
                labelled |= {i.text.casefold() for i in chosen}
    with open(OUT, "a", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(item_dict(it), ensure_ascii=False) + "\n")
    print(f"{len(items)} new sentences from {places} non-benchmark places appended to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
