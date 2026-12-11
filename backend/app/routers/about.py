"""What the system is made of and how well each model scored (for the
frontend's "How it works" page). Read from the files the training and
evaluation scripts write; a model that is not trained yet is null."""

import json
import re
from pathlib import Path

from fastapi import APIRouter

BACKEND = Path(__file__).resolve().parents[2]
TEXT_RESULTS = BACKEND / "data" / "text_dataset" / "results.json"
YOLO_META = BACKEND / "models" / "yolo" / "meta.json"
RETRIEVAL_EVAL = BACKEND / "data" / "guidelines" / "retrieval_eval.md"
EVALUATION = BACKEND / "data" / "evaluation_report.json"        # written by scripts/evaluate.py
BENCHMARK = BACKEND / "data" / "benchmark_report.json"          # written by scripts/benchmark.py

router = APIRouter(prefix="/about", tags=["about"])


def _json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def text_model() -> dict | None:
    r = _json(TEXT_RESULTS)
    if not r:
        return None

    def row(name, key):
        t = (r.get(key) or {}).get("test")
        if not t:
            return None
        e = t["end_to_end"]["micro"]
        return {"method": name, "about_accuracy": t["about"]["accuracy"], "precision": e["precision"],
                "recall": e["recall"], "f1": e["f1"],
                "f1_given_place": t["features_given_about"]["micro"]["f1"]}

    rows = [x for x in (row("Keyword rules (baseline)", "keyword"), row("Zero-shot NLI", "zero_shot"),
                        row("Fine-tuned DeBERTa-v3 NLI", "fine_tuned")) if x]
    return {"base_model": r.get("base_model"), "deployed": r.get("chosen"), "test_sentences": r["counts"].get("test"),
            "train_sentences": r["counts"].get("train"), "rows": rows}


def photo_model() -> dict | None:
    m = _json(YOLO_META)
    if not m:
        return None
    return {"base_model": m.get("base_model"), "epochs": m.get("epochs_run"), "evaluated_on": m.get("evaluated_on"),
            "overall": m.get("overall"), "per_class": m.get("per_class")}


_ROW = re.compile(r"^\|\s*([^|]+?)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|$")


def retrieval() -> list[dict] | None:
    try:
        lines = RETRIEVAL_EVAL.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    rows = []
    for line in lines:
        m = _ROW.match(line.strip())
        if m:
            rows.append({"method": m.group(1), "precision_at_3": float(m.group(2)), "mrr": float(m.group(3))})
    return rows or None


@router.get("/models")
def models():
    return {"text_model": text_model(), "photo_model": photo_model(), "retrieval": retrieval(),
            "evaluation": _json(EVALUATION), "benchmark": _json(BENCHMARK)}
