"""
The text model itself (Step 2): an NLI cross-encoder, zero-shot or fine-tuned.

    NLIScorer       wraps a Hugging Face sequence-classification NLI model:
                    (premise, hypothesis) pairs -> {entailment, neutral, contradiction} probabilities.
    fine_tune       trains it on our labelled pairs (plain PyTorch loop).
    TextAccessModel what the live system uses: the saved model + its
                    thresholds, reading a place's sentences into findings.

torch / transformers are imported lazily so the rest of the backend (and the
test suite) runs without them.
"""

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from app.ml.text_tasks import (FEATURE_KEYS, NLI_LABELS, Pair, Prediction, Thresholds, decide,
                               pairs_for_row)

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "text_nli"
DEFAULT_BASE = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MAX_LEN = 192


def _device(prefer: str | None = None) -> str:
    import torch
    if prefer:
        return prefer
    return "cuda" if torch.cuda.is_available() else "cpu"


class NLIScorer:
    def __init__(self, name_or_path: str, device: str | None = None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.name = str(name_or_path)
        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(name_or_path)
        self.device = _device(device)
        self.model.to(self.device)
        # map our three names onto the model's label ids, whatever order it uses
        id2label = {int(i): str(l).lower() for i, l in self.model.config.id2label.items()}
        self.index = {}
        for name in NLI_LABELS:
            hits = [i for i, l in id2label.items() if l.startswith(name[:6])]
            if len(hits) != 1:
                raise ValueError(f"{self.name}: cannot find the '{name}' label in {id2label}")
            self.index[name] = hits[0]

    def _autocast(self):
        import contextlib
        import torch
        if self.device.startswith("cuda") and torch.cuda.is_bf16_supported():
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _encode(self, pairs: list[Pair]):
        return self.tokenizer([p.premise for p in pairs], [p.hypothesis for p in pairs], truncation="only_first",
                              max_length=MAX_LEN, padding=True, return_tensors="pt").to(self.device)

    def probs(self, pairs: list[Pair], batch_size: int = 32) -> list[dict[str, float]]:
        import torch
        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                with self._autocast():
                    logits = self.model(**self._encode(pairs[i:i + batch_size])).logits
                p = torch.softmax(logits.float(), dim=-1).cpu().tolist()
                out += [{name: row[idx] for name, idx in self.index.items()} for row in p]
        return out

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


LABEL_SMOOTHING = 0.1
AVERAGE_FROM = 2


def _float_state(model) -> dict:
    return {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}


def _load(model, state: dict) -> None:
    current = model.state_dict()
    model.load_state_dict({k: v.to(current[k].device, current[k].dtype) for k, v in state.items()}, strict=False)


def fine_tune(scorer: NLIScorer, pairs: list[Pair], epochs: int, lr: float = 2e-5, batch_size: int = 16,
              seed: int = 13, on_epoch=None, label_smoothing: float = LABEL_SMOOTHING,
              average_from: int | None = AVERAGE_FROM) -> None:
    """Plain PyTorch loop. The labels are mostly "neutral" (a sentence states
    one or two features out of ten), so the loss weighs classes by inverse
    frequency, otherwise "neutral for everything" is the easy minimum.
    on_epoch(epoch) is called after every epoch (validation hook).

    Two things make the result depend less on luck (with 400 sentences, one
    changed label used to move test F1 between 0.70 and 0.81):
      * label smoothing: the model is not pushed to probabilities of exactly
        0 or 1, so the thresholds chosen on cross-validation models still
        fit the final model;
      * weight averaging: from epoch `average_from` on, the model is the
        running average of its weights after each epoch (checkpoint
        averaging), a flatter and steadier solution than the last step.
        The validation hook sees the averaged model, and so does the caller
        at the end, so what is validated is what is deployed."""
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    average, averaged = None, 0
    counts = {n: sum(p.nli_label == n for p in pairs) for n in NLI_LABELS}
    weight = torch.zeros(len(NLI_LABELS))
    for n in NLI_LABELS:
        weight[scorer.index[n]] = len(pairs) / (len(NLI_LABELS) * max(1, counts[n]))
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight.to(scorer.device), label_smoothing=label_smoothing)
    opt = torch.optim.AdamW(scorer.model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(pairs) / batch_size)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    for epoch in range(1, epochs + 1):
        scorer.model.train()
        order = pairs[:]
        random.shuffle(order)
        total = 0.0
        for i in range(0, len(order), batch_size):
            batch = order[i:i + batch_size]
            target = torch.tensor([scorer.index[p.nli_label] for p in batch], device=scorer.device)
            with scorer._autocast():
                logits = scorer.model(**scorer._encode(batch)).logits
            loss = loss_fn(logits.float(), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item() * len(batch)
        print(f"    epoch {epoch}/{epochs}: loss {total / len(order):.3f}")
        if average_from and epoch >= average_from:
            state = _float_state(scorer.model)
            averaged += 1
            if average is None:
                average = state
            else:
                for k in average:
                    average[k] += (state[k] - average[k]) / averaged
            raw = state if epoch < epochs or on_epoch else None
            _load(scorer.model, average)
            if on_epoch:
                on_epoch(epoch)
            if epoch < epochs:
                _load(scorer.model, raw)          # training continues from its own weights
        elif on_epoch:
            on_epoch(epoch)


def row_probs(scorer: NLIScorer, rows: list[dict]) -> list[tuple[dict, dict[str, dict]]]:
    """NLI probabilities of every row's 11 questions: [(about_probs, {feature: probs})]."""
    pairs = [p for r in rows for p in pairs_for_row(r, with_labels=False)]
    probs = scorer.probs(pairs)
    out, i = [], 0
    for _ in rows:
        about = probs[i]
        feats = {k: probs[i + 1 + j] for j, k in enumerate(FEATURE_KEYS)}
        out.append((about, feats))
        i += 1 + len(FEATURE_KEYS)
    return out


def predictions(cached: list[tuple[dict, dict]], t: Thresholds) -> list[Prediction]:
    return [decide(a, f, t) for a, f in cached]


# ── what the live system uses ─────────────────────────────────────────────
@dataclass
class SentenceFinding:
    text: str
    source: str
    url: str
    about_prob: float
    features: dict[str, dict]       # feature -> {"label": present|absent, "confidence": float}


class TextAccessModel:
    """The saved text model (models/text_nli: weights + meta.json with the
    thresholds chosen on validation places)."""

    def __init__(self, path: Path = MODEL_DIR, device: str | None = None):
        meta_path = Path(path) / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No trained text model in {path}: run scripts/train_text_model.py")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.thresholds = Thresholds(**self.meta["thresholds"])
        self.scorer = NLIScorer(str(path), device)

    def read(self, place_name: str, category: str, sentences: list[dict]) -> list[SentenceFinding]:
        """sentences: [{"text", "source", "url", "context"}]. Returns only the
        sentences judged to be about the place, with the features they state."""
        rows = [{"id": str(i), "place_name": place_name, "category": category, "text": s["text"],
                 "source": s.get("source", ""), "context": s.get("context", "")} for i, s in enumerate(sentences)]
        findings = []
        for s, (a, f) in zip(sentences, row_probs(self.scorer, rows)):
            pred = decide(a, f, self.thresholds)
            if not pred.about:
                continue
            feats = {k: {"label": lab, "confidence": round(f[k]["entailment" if lab == "present" else "contradiction"], 3)}
                     for k, lab in pred.labels.items() if lab != "not_stated"}
            findings.append(SentenceFinding(s["text"], s.get("source", ""), s.get("url", ""),
                                            round(pred.about_prob, 3), feats))
        return findings


def save_meta(path: Path, meta: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def thresholds_dict(t: Thresholds) -> dict:
    return asdict(t)
