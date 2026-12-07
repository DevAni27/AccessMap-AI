"""
Build the text model's labelling sheet (Step 2). Needs the evidence dumps;
pre-labelling uses Gemini once, offline (about 1 call per 25 sentences).

    python scripts/build_text_dataset.py                  # latest benchmark + latest training run
    python scripts/build_text_dataset.py --no-prelabel    # empty sheet, label from scratch
    python scripts/build_text_dataset.py --test-run data/evidence_runs/20261207-1405 \
                                         --train-run data/evidence_runs/20261207-1530-training

Writes data/text_dataset/:
    sentences.jsonl          every candidate sentence with its place, source and URL
    prelabels.json           the model's suggested labels
    label_sheet_test.csv     the 20 benchmark places: CHECK EVERY ROW (the gold test set)
    label_sheet_train.csv    the training places: pre-labels used as they are
                             ("silver" labels); correcting some rows is optional
    LABELLING_GUIDE.md       how to label, with examples

Why two sheets: there is time to check a few hundred sentences by hand, not
two thousand. So the model is trained on model-made (silver) labels and
evaluated ONLY on hand-checked (gold) labels of places it never saw: the
reported accuracy is honest even though the training labels are not perfect.

Then: python scripts/import_labels.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.features import FEATURES
from app.ml.text_dataset import SHEET_COLUMNS, build_pool, clean_prelabel, item_dict, to_sheet

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data" / "evidence_runs"
OUT = ROOT / "data" / "text_dataset"
BATCH = 25

GUIDE = """# Labelling guide (text model, Step 2)

Open `label_sheet_test.csv` in Excel. One row = one sentence found about one of
the 20 benchmark places. The columns ABOUT and ENTRANCE ... SEATING are
pre-filled by a model: **check every row and fix what is wrong**; fill rows
the model left empty. Save as CSV (same file name, same columns).

These hand-checked rows are the gold test set: the text model is scored on
them and never trains on them. `label_sheet_train.csv` (other places) is
used as pre-labelled; fixing rows there is optional and only helps.

## ABOUT: Y or N
Y only if the sentence says something about THIS place (column `place`).
- N: another place ("Vaishali Lodge, Katraj" for Vaishali restaurant on FC Road).
- N: lists or directories of other places ("Best wheelchair accessible restaurants in Kalyani Nagar ...").
- N: generic text (policies, a disability-certificate camp, Pune Metro facilities, hotels "near" the place).
- Y: a review, guide, listing or the place's own site describing the place.

## Feature columns: P, A or empty
Only when ABOUT = Y (otherwise leave them all empty).
- P = the sentence says the place HAS it ("lifts to all floors" -> LIFT = P).
- A = the sentence says it is MISSING or unusable ("no lifts", "not wheelchair accessible" -> ENTRANCE = A).
- empty = the sentence says nothing about it. Never guess from silence.

| Column | Meaning |
|---|---|
| ENTRANCE | step-free way in for a wheelchair (level, ramped or lift entrance); "wheelchair accessible" about the place counts |
| STAIRS | steps/stairs on the way in or between main areas (P = there ARE stairs, which is a barrier) |
| RAMP | a ramp usable by wheelchair users |
| LIFT | a passenger lift / elevator (escalators do not count) |
| HANDRAIL | handrails or grab bars |
| TOILET | an accessible / wheelchair / "handicapped" restroom |
| PARKING | accessible / reserved disabled parking or a drop-off point |
| OBSTRUCTION | something blocking the path (P = there IS an obstruction, a barrier) |
| INSIDE | moving around inside is possible / easy for wheelchair users (wide corridors, ground floor accessible) |
| SEATING | accessible seating or service counters |

## Examples
| place | sentence | ABOUT | labels |
|---|---|---|---|
| Amanora Mall | Special restrooms for the handicapped: Available at West Block & East Block. | Y | TOILET=P |
| Fergusson College | A ramp ... allows students on wheelchairs to access the building. However, once inside, there are no lifts | Y | RAMP=P, LIFT=A |
| Lal Mahal | Unfortunately, Lal Mahal is not wheelchair accessible due to ... steps | Y | ENTRANCE=A, STAIRS=P |
| Aga Khan Palace | The ground floor and gardens are wheelchair accessible. | Y | ENTRANCE=P, INSIDE=P |
| Vaishali | VAISHALI LODGE - Pune Saswad Rd Katraj ... No elevators. | N | (all empty) |
| Amanora Mall | Best Wheelchair Accessible restaurants in Amanora Mall ... Book through EazyDiner | N | (all empty) |

Tip: sort or filter by `place` to work place by place; most rows need only a glance.
"""


def latest(pattern_suffix: str) -> Path | None:
    dirs = sorted(d for d in RUNS.iterdir() if d.is_dir() and d.name.endswith(pattern_suffix)) if RUNS.exists() else []
    if pattern_suffix == "":
        dirs = [d for d in dirs if "-" in d.name and d.name.count("-") == 1]   # plain YYYYmmdd-HHMM runs
    return dirs[-1] if dirs else None


def load_dumps(run_dir: Path, split: str) -> list[tuple[dict, str]]:
    return [(json.loads(p.read_text(encoding="utf-8")), split) for p in sorted(run_dir.glob("*.json"))]


def prelabel_prompt(batch) -> str:
    features = "\n".join(f"- {k}: {f.description}" for k, f in FEATURES.items())
    lines = "\n".join(
        json.dumps({"id": it.id, "place": f"{it.place_name} ({it.category}), Pune", "source": it.source,
                    "heading": it.context, "text": it.text}, ensure_ascii=False)
        for it in batch)
    return f"""You label sentences for a wheelchair-accessibility dataset about places in Pune, India.

For each sentence decide:
1. about_place: true only if the sentence describes THAT place (named in "place"). false for another place with a similar name, lists/directories of other places, hotels "near" the place, general news or policies.
2. features (only if about_place is true): for each feature the sentence explicitly mentions, "present" (the place has it) or "absent" (the sentence says it is missing / not accessible). Leave out features the sentence does not mention. Never infer from silence.

FEATURES:
{features}

Note: "stairs" and "pathway_obstruction" are barriers: "present" means the barrier exists.

SENTENCES (one JSON per line):
{lines}

Return JSON only: {{"labels": [{{"id": "...", "about_place": true, "features": {{"ramp": "present"}}}}]}}"""


def prelabel(items) -> dict[str, dict]:
    from app.llm_client import LLMError, generate_json
    out: dict[str, dict] = {}
    for start in range(0, len(items), BATCH):
        batch = items[start:start + BATCH]
        try:
            answer = generate_json(prelabel_prompt(batch))
        except LLMError as e:
            print(f"  pre-label batch {start // BATCH + 1} failed ({e}); those rows stay empty")
            continue
        ids = {it.id for it in batch}
        for raw in (answer.get("labels") if isinstance(answer, dict) else None) or []:
            if isinstance(raw, dict) and raw.get("id") in ids:
                out[raw["id"]] = clean_prelabel(raw)
        print(f"  pre-labelled {min(start + BATCH, len(items))}/{len(items)}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-run", help="benchmark evidence run folder (default: latest)")
    parser.add_argument("--train-run", help="training evidence run folder (default: latest *-training)")
    parser.add_argument("--no-prelabel", action="store_true")
    args = parser.parse_args()

    test_dir = Path(args.test_run) if args.test_run else latest("")
    train_dir = Path(args.train_run) if args.train_run else latest("-training")
    if not test_dir or not test_dir.exists():
        sys.exit("No benchmark evidence run found: run scripts/evidence_report.py first.")
    if not train_dir or not train_dir.exists():
        sys.exit("No training evidence run found: run scripts/discover_places.py, then\n"
                 "  python scripts/evidence_report.py --file data/training_places.json --tag training")
    print(f"test  (benchmark places): {test_dir.name}\ntrain (other places):     {train_dir.name}")

    items = build_pool(load_dumps(train_dir, "train") + load_dumps(test_dir, "test"))
    n_train = sum(i.split == "train" for i in items)
    print(f"{len(items)} sentences: {n_train} train, {len(items) - n_train} test "
          f"({sum(i.mentions_access for i in items)} mention accessibility)")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sentences.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(item_dict(it), ensure_ascii=False) + "\n")

    labels = {} if args.no_prelabel else prelabel(items)
    (OUT / "prelabels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")
    # utf-8 with BOM so Excel shows Marathi/Hindi characters and symbols correctly
    for split in ("test", "train"):
        part = [it for it in items if it.split == split]
        (OUT / f"label_sheet_{split}.csv").write_text(to_sheet(part, labels), encoding="utf-8-sig", newline="")
    (OUT / "LABELLING_GUIDE.md").write_text(GUIDE, encoding="utf-8")
    print(f"\nPre-labelled {len(labels)}/{len(items)} sentences.")
    print(f"Open {OUT / 'label_sheet_test.csv'} in Excel, check EVERY row (LABELLING_GUIDE.md),")
    print("save as CSV with the same name, then run: python scripts/import_labels.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
