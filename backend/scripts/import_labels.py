"""
Import the corrected labelling sheet into the training data (Step 2).

    python scripts/import_labels.py

Reads data/text_dataset/labelled_test.csv / labelled_train.csv (or, if absent, the
label_sheet_*.csv files as saved from Excel) and
sentences.jsonl, checks every cell, and writes data/text_dataset/labelled.jsonl:
one sentence per line with its split, ABOUT and a label for each feature.
Prints how many examples each feature has per split: features with very
few examples will be reported honestly as such in the evaluation.
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ml.text_dataset import SHEET_COLUMNS, SheetError, read_sheet

DATA = Path(__file__).resolve().parents[1] / "data" / "text_dataset"


def main() -> int:
    labels = {}
    sheets = []
    for split, strict in (("test", True), ("train", False)):
        # labelled_<split>.csv: the finished labels (a copy, so a sheet open in Excel is no problem)
        sheet = DATA / f"labelled_{split}.csv"
        if not sheet.exists():
            sheet = DATA / f"label_sheet_{split}.csv"
        if not sheet.exists():
            sys.exit(f"No {sheet.name}: run scripts/build_text_dataset.py first.")
        sheets.append((sheet, strict))
    # round 2+: more TRAINING sentences (from places the discovery agent assessed)
    sheets += [(p, False) for p in sorted(DATA.glob("labelled_train_round*.csv"))]
    for sheet, strict in sheets:
        raw = sheet.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252")        # Excel "CSV" (not "CSV UTF-8") on Windows
        try:
            labels.update(read_sheet(text, require_all=strict))
        except SheetError as e:
            sys.exit(f"{sheet.name} has problems, fix them and run again:\n{e}")

    items = []
    for name in ("sentences.jsonl", "sentences_round2.jsonl"):
        if (DATA / name).exists():
            items += [json.loads(line) for line in (DATA / name).read_text(encoding="utf-8").splitlines() if line]
    out, missing = [], 0
    for it in items:
        lab = labels.get(it["id"])
        if lab is None:
            missing += 1
            continue
        out.append({**it, "about": lab["about"], "labels": lab["labels"]})
    with open(DATA / "labelled.jsonl", "w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"{len(out)} labelled sentences ({missing} rows of sentences.jsonl not in the sheet)")
    for split in ("train", "test"):
        rows = [r for r in out if r["split"] == split]
        about = sum(r["about"] for r in rows)
        print(f"\n{split}: {len(rows)} sentences, {about} about their place")
        print(f"  {'FEATURE':12} {'PRESENT':>7} {'ABSENT':>6}")
        for key, col in SHEET_COLUMNS.items():
            c = Counter(r["labels"][key] for r in rows)
            print(f"  {col:12} {c['present']:>7} {c['absent']:>6}")
    print(f"\nWritten to {DATA / 'labelled.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
