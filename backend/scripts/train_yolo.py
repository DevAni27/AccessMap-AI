"""
Train the photo model (Step 3): YOLOv8 fine-tuned on the merged dataset.
Needs scripts/prepare_yolo_data.py first.

    python scripts/train_yolo.py                     # yolov8s, up to 40 epochs (RTX 3060: about 1 hour)
    python scripts/train_yolo.py --epochs 20         # quicker
    python scripts/train_yolo.py --model yolov8n.pt  # smaller, faster, a bit less accurate
    python scripts/train_yolo.py --batch 8           # if the GPU runs out of memory
    python scripts/train_yolo.py --resume            # continue an interrupted run (sleep, crash)
    python scripts/train_yolo.py --evaluate-only     # score + install the best weights saved so far

Training stops early when validation mAP has not improved for 10 epochs.
The best epoch (by validation) is then scored ONCE on the test split and
saved for the live system:
    models/yolo/accessibility.pt + meta.json
    data/yolo/results.md        per-class precision, recall, mAP50, mAP50-95
Training curves, confusion matrix and sample predictions: models/yolo_runs/accessibility/
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ml.yolo_data import CLASSES

BACKEND = Path(__file__).resolve().parents[1]
DATA = BACKEND / "data" / "yolo"                                  # reports
MERGED = Path(os.environ.get("ACCESSMAP_YOLO_DIR") or DATA) / "merged"   # images (see prepare_yolo_data.py)
MODELS = BACKEND / "models"


def per_class(metrics) -> dict[str, dict]:
    box = metrics.box
    out = {}
    for i, cls in enumerate(box.ap_class_index):
        out[CLASSES[int(cls)]] = {"precision": round(float(box.p[i]), 3), "recall": round(float(box.r[i]), 3),
                                  "map50": round(float(box.ap50[i]), 3), "map50_95": round(float(box.ap[i]), 3)}
    return out


def label_counts(labels_dir: Path) -> dict[str, int]:
    counts = {c: 0 for c in CLASSES}
    for f in labels_dir.glob("*.txt"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                counts[CLASSES[int(line.split()[0])]] += 1
    return counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run from its last saved epoch (same settings as before)")
    ap.add_argument("--evaluate-only", action="store_true",
                    help="no training: score the best weights saved so far and install them")
    args = ap.parse_args()

    data_yaml = MERGED / "data.yaml"
    if not data_yaml.exists():
        sys.exit("No merged dataset: run scripts/prepare_yolo_data.py first.")
    import numpy as np
    import torch
    from ultralytics import YOLO
    if not hasattr(np, "trapz"):              # removed in NumPy 2.4; ultralytics 8.3.40 still calls it
        np.trapz = np.trapezoid
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"training {args.model} on {'GPU ' + torch.cuda.get_device_name(0) if device == 0 else 'CPU (slow!)'}")

    t0 = time.time()
    run_dir = MODELS / "yolo_runs" / "accessibility"
    last = run_dir / "weights" / "last.pt"
    if args.evaluate_only or args.resume:
        if not last.exists():
            sys.exit(f"No saved run in {run_dir}: train first.")
    if args.resume:
        print(f"resuming {last}")
        YOLO(str(last)).train(resume=True)
    elif not args.evaluate_only:
        YOLO(args.model).train(data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                               device=device, workers=args.workers, patience=10, seed=0, deterministic=False,
                               project=str(MODELS / "yolo_runs"), name="accessibility", exist_ok=True, plots=True)
    best = run_dir / "weights" / "best.pt"
    epochs_run = max(0, len((run_dir / "results.csv").read_text(encoding="utf-8").splitlines()) - 1) \
        if (run_dir / "results.csv").exists() else 0
    print(f"\nbest weights: {best}  ({epochs_run} epochs run; {(time.time() - t0) / 60:.0f} min)")

    trained = YOLO(str(best))
    has_test = any((MERGED / "test" / "images").iterdir())
    split = "test" if has_test else "val"
    metrics = trained.val(data=str(data_yaml), split=split, imgsz=args.imgsz, batch=args.batch, device=device,
                          plots=True, project=str(MODELS / "yolo_runs"), name=f"accessibility_{split}", exist_ok=True)
    classes = per_class(metrics)
    support = label_counts(MERGED / split / "labels")
    for c, n in support.items():                 # a class with examples but no correct detection scores 0
        if n and c not in classes:
            classes[c] = {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0}
        if c in classes:
            classes[c]["boxes"] = n
    overall = {"precision": round(float(metrics.box.mp), 3), "recall": round(float(metrics.box.mr), 3),
               "map50": round(float(metrics.box.map50), 3), "map50_95": round(float(metrics.box.map), 3)}

    out_dir = MODELS / "yolo"
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out_dir / "accessibility.pt")
    meta = {"base_model": args.model, "classes": CLASSES, "epochs_run": epochs_run,
            "imgsz": args.imgsz, "evaluated_on": split, "overall": overall, "per_class": classes}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    lines = [f"# Photo model results ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"YOLOv8 (`{args.model}`, {args.imgsz}px) fine-tuned on the merged Roboflow Universe datasets "
             f"(data/yolo/dataset_report.md). Scored once on the **{split}** split, which was never used for "
             "training or for choosing the epoch.", "",
             "| Class | Boxes | Precision | Recall | mAP50 | mAP50-95 |", "|---|---|---|---|---|---|",
             f"| **all** | {sum(support.values())} | {overall['precision']:.2f} | {overall['recall']:.2f} | "
             f"**{overall['map50']:.2f}** | {overall['map50_95']:.2f} |"]
    for c in CLASSES:
        m = classes.get(c)
        lines.append(f"| {c} | " + (f"{m['boxes']} | {m['precision']:.2f} | {m['recall']:.2f} | {m['map50']:.2f} | "
                                     f"{m['map50_95']:.2f} |" if m else "0 | no examples | | | |"))
    lines += ["", f"Curves, confusion matrix, sample predictions: `models/yolo_runs/accessibility/` and "
                  f"`models/yolo_runs/accessibility_{split}/`."]
    (DATA / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[4:]))
    print(f"\nSaved {out_dir / 'accessibility.pt'}  ({(time.time() - t0) / 60:.0f} min in total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
