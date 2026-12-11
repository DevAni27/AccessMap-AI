"""The /about/models page reads the training and evaluation outputs."""

import json

from app.routers import about


def test_models_page_reads_every_result_file(tmp_path, monkeypatch):
    text = {"base_model": "deberta", "chosen": "fine_tuned", "counts": {"train": 160, "test": 163},
            **{k: {"test": {"about": {"accuracy": a},
                            "features_given_about": {"micro": {"f1": 0.8}},
                            "end_to_end": {"micro": {"precision": 0.7, "recall": 0.6, "f1": f}}}}
               for k, a, f in (("keyword", 0.63, 0.62), ("zero_shot", 0.34, 0.40), ("fine_tuned", 0.83, 0.74))}}
    (tmp_path / "t.json").write_text(json.dumps(text))
    (tmp_path / "y.json").write_text(json.dumps({"base_model": "yolov8s.pt", "epochs_run": 30, "evaluated_on": "test",
                                                 "overall": {"map50": 0.78}, "per_class": {"ramp": {"map50": 0.75}}}))
    (tmp_path / "r.md").write_text("| Method | Precision@3 | MRR |\n|---|---|---|\n| BM25 only | 0.64 | 0.78 |\n"
                                   "| Hybrid + cross-encoder re-ranking | 0.63 | 0.88 |\n")
    monkeypatch.setattr(about, "TEXT_RESULTS", tmp_path / "t.json")
    monkeypatch.setattr(about, "YOLO_META", tmp_path / "y.json")
    monkeypatch.setattr(about, "RETRIEVAL_EVAL", tmp_path / "r.md")
    out = about.models()
    assert [r["f1"] for r in out["text_model"]["rows"]] == [0.62, 0.40, 0.74]
    assert out["photo_model"]["overall"]["map50"] == 0.78
    assert out["retrieval"][1] == {"method": "Hybrid + cross-encoder re-ranking", "precision_at_3": 0.63, "mrr": 0.88}


def test_missing_files_are_null(tmp_path, monkeypatch, client):
    for name in ("TEXT_RESULTS", "YOLO_META", "RETRIEVAL_EVAL", "EVALUATION", "BENCHMARK"):
        monkeypatch.setattr(about, name, tmp_path / "missing")
    assert client.get("/about/models").json() == {"text_model": None, "photo_model": None, "retrieval": None,
                                                  "evaluation": None, "benchmark": None}
