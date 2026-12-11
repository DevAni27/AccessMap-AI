"""
Train and evaluate the text model (Step 2). Needs requirements-ml.txt and
data/text_dataset/labelled.jsonl (scripts/import_labels.py).

    python scripts/train_text_model.py                 # full run (GPU: a few minutes)
    python scripts/train_text_model.py --epochs 3      # fewer epochs
    python scripts/train_text_model.py --model cross-encoder/nli-deberta-v3-small   # smaller base model

What it does, in order (every number is printed and saved):
  1. Keyword baseline: regexes + negation words (what a rule system does).
  2. Zero-shot NLI: the pre-trained model as it is.
  3. Fine-tuned NLI, 4-fold cross-validation over the TRAIN places: each fold
     trains on 3/4 of the places and is scored on the other 1/4, after every
     epoch. That gives an honest "validation" score for every training
     sentence, used to choose the number of epochs and the decision
     thresholds (zero-shot's thresholds are chosen the same way).
     Then one final model is trained on ALL train places.
  5. Scores all three on the TEST places (the 20 benchmark places, never
     used for training or for any choice), writes
        data/text_dataset/results.md / results.json
     and saves the better of zero-shot / fine-tuned (by VALIDATION score) to
        models/text_nli/   (what the live system loads)
"""

import argparse
import hashlib
import gc
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ml.text_dataset import SHEET_COLUMNS
from app.ml.text_model import (AVERAGE_FROM, DEFAULT_BASE, LABEL_SMOOTHING, MODEL_DIR, NLIScorer, fine_tune, predictions, row_probs, save_meta,
                               thresholds_dict)
from app.ml.text_tasks import Thresholds, choose_epoch, evaluate, keyword_predict, place_folds, training_pairs

DATA = Path(__file__).resolve().parents[1] / "data" / "text_dataset"
ABOUT_GRID = [round(0.1 + 0.05 * i, 2) for i in range(17)]          # 0.10 .. 0.90
FEATURE_GRID = [round(0.35 + 0.05 * i, 2) for i in range(12)]       # 0.35 .. 0.90


def headline(scores: dict) -> float:
    """The one number used for choices: end-to-end micro F1 (what users see)."""
    return scores["end_to_end"]["micro"]["f1"]


def tune(rows, cached) -> tuple[Thresholds, dict]:
    """Thresholds from a grid search on out-of-fold predictions. The grid's
    single best cell is often a spike (Dec 11: about=0.85/feature=0.80 at
    validation 0.74, test 0.69), so each cell is judged by the mean F1 of its
    3x3 neighbourhood: thresholds in the middle of a good region, which
    transfer better to a model trained on all the data."""
    grid = {}
    for i, ta in enumerate(ABOUT_GRID):
        for j, tf in enumerate(FEATURE_GRID):
            s = evaluate(rows, predictions(cached, Thresholds(ta, tf)))
            grid[i, j] = (headline(s), s)

    def smoothed(i, j):
        near = [grid[a, b][0] for a in (i - 1, i, i + 1) for b in (j - 1, j, j + 1) if (a, b) in grid]
        return sum(near) / len(near)

    i, j = max(grid, key=lambda c: (round(smoothed(*c), 4), grid[c][0], grid[c][1]["about"]["accuracy"]))
    return Thresholds(ABOUT_GRID[i], FEATURE_GRID[j]), grid[i, j][1]


def free(scorer) -> None:
    import torch
    del scorer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def line(name: str, s: dict) -> str:
    a, g, e = s["about"], s["features_given_about"]["micro"], s["end_to_end"]["micro"]
    return (f"| {name} | {a['accuracy']:.2f} | {a['about_no']['f1']:.2f} | "
            f"{g['precision']:.2f} / {g['recall']:.2f} / **{g['f1']:.2f}** | "
            f"{e['precision']:.2f} / {e['recall']:.2f} / **{e['f1']:.2f}** |")


def per_feature_table(s: dict) -> str:
    out = ["| Feature | present F1 (support) | absent F1 (support) |", "|---|---|---|"]
    for key, col in SHEET_COLUMNS.items():
        pf = s["features_given_about"]["per_feature"][key]
        cells = [f"{pf[lab]['f1']:.2f} ({pf[lab]['support']})" if pf[lab]["support"] else "no examples"
                 for lab in ("present", "absent")]
        out.append(f"| {col} | {cells[0]} | {cells[1]} |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_BASE)
    ap.add_argument("--epochs", type=int, default=6, help="maximum epochs (the best is chosen on validation)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--folds", type=int, default=4)
    # Tried on Dec 11 with 2 swaps per sentence: cross-validation 0.73 -> 0.72 and the ABOUT threshold fell
    # to 0.15 (it let wrong-place sentences back in), so augmentation is off by default.
    ap.add_argument("--full", action="store_true",
                    help="redo cross-validation even if the data and settings are the same as the last run")
    ap.add_argument("--reuse-cv", action="store_true",
                    help="reuse the last run's cross-validation (for a results.json written before fingerprints)")
    ap.add_argument("--swaps", type=int, default=0,
                    help="place-swap ABOUT pairs per sentence that names its place (0 = no augmentation)")
    args = ap.parse_args()

    path = DATA / "labelled.jsonl"
    if not path.exists():
        sys.exit("No labelled.jsonl: run scripts/import_labels.py first.")
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    folds = place_folds(train, k=args.folds)
    val = [r for f in folds for r in f]          # every train row, scored out-of-fold
    print(f"sentences: {len(train)} train ({len({r['place_key'] for r in train})} places, "
          f"{args.folds}-fold cross-validation) / {len(test)} test ({len({r['place_key'] for r in test})} benchmark places)")
    t0 = time.time()
    results = {"base_model": args.model, "counts": {"train": len(train), "test": len(test), "folds": args.folds}}
    # Cross-validation only depends on the training data and the settings: when both are unchanged since the
    # last run, its epoch-by-epoch scores are reused and only the final model is trained (minutes, not 17).
    settings = {"model": args.model, "epochs": args.epochs, "lr": args.lr, "batch": args.batch_size,
                "folds": args.folds, "swaps": args.swaps, "label_smoothing": LABEL_SMOOTHING,
                "average_from": AVERAGE_FROM}
    fingerprint = hashlib.sha1(json.dumps([settings, sorted((r["id"], r["text"], r["about"], r["labels"])
                                                             for r in train)], sort_keys=True).encode()).hexdigest()
    results["fingerprint"] = fingerprint
    try:
        prev = json.loads((DATA / "results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        prev = {}
    reuse = (not args.full and "history" in prev.get("fine_tuned", {}) and "zero_shot" in prev
             and (prev.get("fingerprint") == fingerprint or (args.reuse_cv and prev.get("counts") == results["counts"])))
    # The out-of-fold probabilities themselves are kept too, so a change to how epochs or thresholds are chosen
    # needs no retraining: they are simply re-tuned.
    oof_path = DATA / "cv_probs.json"
    try:
        oof_cache = json.loads(oof_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        oof_cache = {}
    cached_oof = None if args.full or oof_cache.get("fingerprint") != fingerprint else \
        {int(e): v for e, v in oof_cache["oof"].items()}

    # 1. keyword baseline
    kw_val = evaluate(val, [keyword_predict(r) for r in val])
    kw_test = evaluate(test, [keyword_predict(r) for r in test])
    results["keyword"] = {"validation": kw_val, "test": kw_test}
    print(f"\n[1/3] keyword baseline: validation {headline(kw_val):.2f}, test {headline(kw_test):.2f}")

    # 2. zero-shot (nothing is trained, so all train rows are validation)
    if reuse:
        results["zero_shot"] = prev["zero_shot"]
        zs_val = prev["zero_shot"]["validation"]
        print(f"\n[2/3] zero-shot: reused from the last run (same data and settings): "
              f"validation {headline(zs_val):.2f}, test {headline(prev['zero_shot']['test']):.2f}")
    else:
        print(f"\n[2/3] zero-shot {args.model} (the first run downloads it)")
        scorer = NLIScorer(args.model)
        print(f"    device: {scorer.device}")
        zs_t, zs_val = tune(val, row_probs(scorer, val))
        zs_test = evaluate(test, predictions(row_probs(scorer, test), zs_t))
        results["zero_shot"] = {"thresholds": thresholds_dict(zs_t), "validation": zs_val, "test": zs_test}
        print(f"    thresholds {zs_t}: validation {headline(zs_val):.2f}, test {headline(zs_test):.2f}")
        free(scorer)

    # 3. fine-tune: cross-validation picks the epochs and thresholds
    extra = len(training_pairs(train, args.swaps)) - len(training_pairs(train))
    print(f"\n[3/3] fine-tuning, {args.folds}-fold cross-validation, up to {args.epochs} epochs; "
          f"place-swap augmentation: {extra} extra ABOUT pairs")
    oof: dict[int, list] = {e: [] for e in range(1, args.epochs + 1)}     # epoch -> out-of-fold probs, in val order
    if cached_oof is not None:
        print("  cross-validation predictions reused from the last run (same data and settings; --full redoes it)")
        history = []
        for e, cached in sorted(cached_oof.items()):
            t, sc = tune(val, cached)
            history.append({"epoch": e, "thresholds": thresholds_dict(t), "validation_f1": headline(sc), "scores": sc})
            print(f"    after {e} epoch(s): validation {headline(sc):.2f} (about accuracy {sc['about']['accuracy']:.2f})")
    elif reuse:
        history = prev["fine_tuned"]["history"]
        print("  cross-validation reused from the last run (same data and settings; --full redoes it):")
        for h in history:
            print(f"    after {h['epoch']} epoch(s): validation {h['validation_f1']:.2f}")
    else:
        for i, held in enumerate(folds, start=1):
            fit = [r for j, f in enumerate(folds, start=1) if j != i for r in f]
            print(f"  fold {i}/{args.folds}: train {len(fit)} sentences, validate {len(held)}")
            scorer = NLIScorer(args.model)
            fine_tune(scorer, training_pairs(fit, args.swaps), args.epochs, lr=args.lr, batch_size=args.batch_size,
                      on_epoch=lambda e: oof[e].extend(row_probs(scorer, held)))
            free(scorer)
        oof_path.write_text(json.dumps({"fingerprint": fingerprint, "oof": oof}), encoding="utf-8")
        history = []
        for e, cached in oof.items():
            t, sc = tune(val, cached)
            history.append({"epoch": e, "thresholds": thresholds_dict(t), "validation_f1": headline(sc), "scores": sc})
            print(f"    after {e} epoch(s): validation {headline(sc):.2f} (about accuracy {sc['about']['accuracy']:.2f})")
    best = choose_epoch(history)
    ft_t = Thresholds(**best["thresholds"])
    print(f"    chosen: {best['epoch']} epoch(s) (best mean with its neighbours), thresholds {ft_t}; "
          f"training the final model on all {len(train)} sentences")
    scorer = NLIScorer(args.model)
    fine_tune(scorer, training_pairs(train, args.swaps), best["epoch"], lr=args.lr, batch_size=args.batch_size)
    ft_test = evaluate(test, predictions(row_probs(scorer, test), ft_t))
    results["fine_tuned"] = {"epochs": best["epoch"], "thresholds": thresholds_dict(ft_t), "swaps": args.swaps,
                             "validation": best.get("scores", {}), "test": ft_test,
                             "history": [{k: v for k, v in h.items() if k != "scores"} for h in history]}

    # choose by VALIDATION (the test set never decides anything)
    use_ft = best["validation_f1"] >= headline(zs_val)
    chosen = "fine_tuned" if use_ft else "zero_shot"
    if use_ft:
        scorer.save(MODEL_DIR)
    else:
        free(scorer)
        scorer = NLIScorer(args.model)
        scorer.save(MODEL_DIR)
    save_meta(MODEL_DIR, {
        "kind": chosen, "base_model": args.model,
        "thresholds": results[chosen]["thresholds"],
        "trained_on": (f"{len(train)} sentences from the training places (+{extra} place-swap ABOUT pairs)"
                       if use_ft else "nothing (zero-shot)"),
        "test_end_to_end_f1": headline(results[chosen]["test"]),
        "labels": "labelled by Claude following LABELLING_GUIDE.md, spot-checked by the team",
    })
    results["chosen"] = chosen
    (DATA / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    md = [f"# Text model results ({time.strftime('%Y-%m-%d %H:%M')})", "",
          f"Base model: `{args.model}`. Test = {len(test)} sentences from the 20 benchmark places, "
          f"never used for training or for any choice. Epochs and thresholds were chosen by "
          f"{args.folds}-fold cross-validation over the {len(train)} sentences of the training places "
          f"(whole places held out). Fine-tuning adds {extra} place-swap ABOUT pairs (a sentence that names "
          f"its place, asked about another place of the same kind: not about it). Training uses label smoothing "
          f"{LABEL_SMOOTHING} and averages the weights of every epoch from epoch {AVERAGE_FROM} on; epochs and "
          f"thresholds are taken from the middle of the best region of the cross-validation scores, not a single peak.",
          "",
          "| Method | ABOUT accuracy | ABOUT 'not this place' F1 | Features, given the right place: P / R / F1 "
          "| End to end: P / R / F1 |", "|---|---|---|---|---|",
          line("Keyword rules (baseline)", kw_test), line("Zero-shot NLI", results["zero_shot"]["test"]),
          line(f"Fine-tuned NLI ({best['epoch']} epochs)", ft_test), "",
          "Cross-validation (training places, out-of-fold): "
          f"keyword {headline(kw_val):.2f}, zero-shot {headline(zs_val):.2f}, fine-tuned {best['validation_f1']:.2f} "
          "(end-to-end F1).", "",
          f"Deployed: **{chosen.replace('_', '-')}** (chosen on validation).", "",
          f"## Per feature ({chosen.replace('_', '-')}, test, given the right place)", "",
          per_feature_table(results[chosen]["test"]), "",
          "Support = number of test labels. Features with few or no examples cannot be judged from this test set."]
    (DATA / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md[4:13]))
    print(f"\nDeployed {chosen} model to {MODEL_DIR}  ({(time.time() - t0) / 60:.1f} min)")
    print(f"Full report: {DATA / 'results.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
