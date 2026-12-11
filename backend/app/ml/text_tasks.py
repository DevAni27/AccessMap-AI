"""
The text model's task, decisions, baseline and metrics (Step 2) — no torch here.

The model is an NLI cross-encoder (premise, hypothesis) -> entailment /
neutral / contradiction. One sentence about a place becomes 11 questions:

    ABOUT     premise  "<source>: <sentence>"
              hypothesis "This text is about <place>, a <category> in Pune."
              entailment = it describes this place.
    FEATURES  premise  "<place>: <sentence>"   (so "It has lifts" resolves)
              hypothesis e.g. "<place> has a ramp for wheelchair users."
              entailment = present, contradiction = absent, neutral = not stated.

Why NLI: we have a few hundred labelled sentences, far too few to teach a
classifier from scratch what "ramp" means. An NLI model already knows that
"no lifts inside" contradicts "has a lift"; fine-tuning only adapts it to
our sentences. It also works for features with almost no examples.

Barrier features (stairs, obstruction) are phrased as the barrier existing,
so "present" means the barrier IS there, as in the labelling sheet.
"""

import random
import re
from dataclasses import dataclass, field

from app.ml.text_dataset import SHEET_COLUMNS

FEATURE_KEYS = list(SHEET_COLUMNS)

HYPOTHESES = {
    "accessible_entrance": "{place} has a wheelchair accessible entrance.",
    "stairs": "{place} has steps or stairs that visitors must climb.",
    "ramp": "{place} has a ramp for wheelchair users.",
    "lift_or_elevator_sign": "{place} has a lift or elevator.",
    "handrail": "{place} has handrails or grab bars.",
    "accessible_toilet_sign": "{place} has an accessible toilet for wheelchair users.",
    "accessible_parking_sign": "{place} has parking for disabled visitors.",
    "pathway_obstruction": "The path at {place} is blocked by obstructions.",
    "accessible_internal_movement": "Wheelchair users can move around inside {place}.",
    "accessible_seating": "{place} has accessible seating for wheelchair users.",
}
assert set(HYPOTHESES) == set(FEATURE_KEYS)
ABOUT_HYPOTHESIS = "This text is about {place}, a {category} in Pune."

SOURCE_WORDS = {"search snippet": "A search result", "result page": "A web page",
                "official website": "The place's own website"}

# NLI label <-> our labels
NLI_FOR_LABEL = {"present": "entailment", "absent": "contradiction", "not_stated": "neutral"}
NLI_LABELS = ("entailment", "neutral", "contradiction")


@dataclass
class Pair:
    premise: str
    hypothesis: str
    nli_label: str           # entailment | neutral | contradiction
    row_id: str
    task: str                # "about" or a feature key


def about_premise(row: dict) -> str:
    context = f" ({row['context']})" if row.get("context") else ""
    return f"{SOURCE_WORDS.get(row.get('source'), 'A text')}{context}: {row['text']}"


def feature_premise(row: dict) -> str:
    return f"{row['place_name']}: {row['text']}"


def about_hypothesis(row: dict) -> str:
    return ABOUT_HYPOTHESIS.format(place=row["place_name"], category=row.get("category") or "place")


def feature_hypothesis(row: dict, key: str) -> str:
    return HYPOTHESES[key].format(place=row["place_name"])


def pairs_for_row(row: dict, with_labels: bool = True) -> list[Pair]:
    """The 11 NLI questions of one sentence. Feature questions of a sentence
    that is NOT about its place are not training material (they would teach
    "neutral" for sentences that do state features, of another place)."""
    rid = row.get("id", "")
    about_label = ("entailment" if row["about"] else "contradiction") if with_labels else ""
    pairs = [Pair(about_premise(row), about_hypothesis(row), about_label, rid, "about")]
    if with_labels and not row["about"]:
        return pairs
    for key in FEATURE_KEYS:
        label = NLI_FOR_LABEL[row["labels"][key]] if with_labels else ""
        pairs.append(Pair(feature_premise(row), feature_hypothesis(row, key), label, rid, key))
    return pairs


SWAPS_PER_SENTENCE = 2


def swapped_about_pairs(rows: list[dict], per_sentence: int = SWAPS_PER_SENTENCE, seed: int = 7) -> list[Pair]:
    """Contrastive ABOUT pairs (place-swap augmentation). A sentence that is
    about its place AND names it ("... at Ruby Hall Clinic, Pune ...") is
    asked about another place of the same kind, whose name it does not
    contain: "not about it". Without these the model can learn that a
    certain kind of text is about the place in question whatever the name
    says (the same Ruby Hall listing was labelled "not about Red blood
    hospital" and the model then rejected it for Ruby Hall itself)."""
    rng = random.Random(seed)
    places: dict[str, dict[str, str]] = {}           # category -> place_key -> place_name
    for r in rows:
        places.setdefault(r.get("category") or "place", {})[r["place_key"]] = r["place_name"]
    pairs = []
    for r in rows:
        own = name_words(r["place_name"])
        text = r["text"].lower()
        if not r["about"] or not own or not any(w in text for w in own):
            continue
        others = [(k, n) for k, n in places.get(r.get("category") or "place", {}).items()
                  if k != r["place_key"] and name_words(n) and not any(w in text for w in name_words(n))
                  and not (name_words(n) & own)]
        for key, name in rng.sample(others, min(per_sentence, len(others))):
            other = {**r, "place_name": name, "place_key": key}
            pairs.append(Pair(about_premise(other), about_hypothesis(other), "contradiction",
                              f"{r.get('id', '')}~{key}", "about"))
    return pairs


def training_pairs(rows: list[dict], swaps: int = 0) -> list[Pair]:
    pairs = [p for r in rows for p in pairs_for_row(r)]
    return pairs + (swapped_about_pairs(rows, swaps) if swaps else [])


# ── decisions ─────────────────────────────────────────────────────────────
@dataclass
class Thresholds:
    about: float = 0.5
    feature: float = 0.5


@dataclass
class Prediction:
    about: bool
    about_prob: float
    labels: dict[str, str]                       # feature -> present | absent | not_stated
    probs: dict[str, dict[str, float]] = field(default_factory=dict)   # feature -> nli probs
    raw_labels: dict[str, str] = field(default_factory=dict)  # feature reading even if about is False


def decide_feature(p: dict[str, float], threshold: float) -> str:
    """present / absent only when that answer is the most likely AND confident."""
    best = max(NLI_LABELS, key=lambda k: p.get(k, 0.0))
    if best == "entailment" and p["entailment"] >= threshold:
        return "present"
    if best == "contradiction" and p["contradiction"] >= threshold:
        return "absent"
    return "not_stated"


def decide(about_probs: dict[str, float], feature_probs: dict[str, dict[str, float]],
           t: Thresholds) -> Prediction:
    about_prob = about_probs.get("entailment", 0.0)
    about = about_prob >= t.about
    raw = {k: decide_feature(feature_probs[k], t.feature) for k in FEATURE_KEYS}
    labels = raw if about else {k: "not_stated" for k in FEATURE_KEYS}
    return Prediction(about, about_prob, labels, feature_probs, raw)


# ── keyword baseline (what a rule-based system would do) ─────────────────
_KW = {
    "accessible_entrance": r"wheel ?chair[- ]?(accessible|friendly)|step[- ]free|barrier[- ]free|accessible entrance",
    "stairs": r"\bstairs?\b|\bsteps\b|staircases?|flights? of",
    "ramp": r"\bramps?\b",
    "lift_or_elevator_sign": r"\blifts?\b|\belevators?\b",
    "handrail": r"hand ?rails?|grab ?bars?|railings?",
    "accessible_toilet_sign": r"(accessible|wheel ?chair|disabled|handicap\w*)[- ]?(accessible )?(toilets?|rest ?rooms?|washrooms?)"
                              r"|(toilets?|rest ?rooms?|washrooms?) for (the )?(disabled|handicapped|wheel ?chair)",
    "accessible_parking_sign": r"(accessible|wheel ?chair|disabled|handicap\w*)[- ]?(accessible )?(parking|car ?park)|drop[- ]off",
    "pathway_obstruction": r"obstruct\w*|\bblocked\b|encroach\w*",
    "accessible_internal_movement": r"wide (corridors?|aisles?)|ground floor (is |are )?(wheel ?chair )?accessible|move around",
    "accessible_seating": r"(wheel ?chair|accessible)[- ]?(accessible )?seat(ing|s)?|seats? for (the )?(disabled|wheel ?chair)",
}
KEYWORDS = {k: re.compile(v, re.IGNORECASE) for k, v in _KW.items()}
assert set(KEYWORDS) == set(FEATURE_KEYS)
NEGATION = re.compile(r"\b(no|not|without|lacks?|lacking|unavailable|inaccessible|absence|isn't|aren't|doesn't|"
                      r"don't|cannot|can't|nor)\b", re.IGNORECASE)
_NAME_STOP = {"the", "of", "and", "pune", "mall", "college", "hospital", "museum", "palace", "restaurant", "cafe",
              "institute", "university", "management", "studies", "clinic", "centre", "center", "road", "hotel",
              "school", "engineering", "technology", "bakery", "garden", "temple", "market", "shop"}


def name_words(place_name: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", place_name.lower()) if w not in _NAME_STOP}


def keyword_predict(row: dict) -> Prediction:
    """ABOUT = the sentence names the place (or is on its own site);
    a feature = its keyword, made 'absent' by a negation within 6 words."""
    text = row["text"]
    words = name_words(row["place_name"])
    about = row.get("source") == "official website" or any(w in text.lower() for w in words)
    raw = {}
    for key, rx in KEYWORDS.items():
        m = rx.search(text)
        if not m:
            raw[key] = "not_stated"
            continue
        before = " ".join(text[:m.start()].split()[-6:])
        after = " ".join(text[m.end():].split()[:3])
        raw[key] = "absent" if NEGATION.search(before) or NEGATION.search(after) else "present"
    labels = raw if about else {k: "not_stated" for k in FEATURE_KEYS}
    return Prediction(about, 1.0 if about else 0.0, labels, {}, raw)


# ── metrics ───────────────────────────────────────────────────────────────
def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "support": tp + fn}


def evaluate(rows: list[dict], preds: list[Prediction]) -> dict:
    """ABOUT: accuracy and F1 of both answers.
    features_given_about: feature labels on sentences that ARE about their
        place (the reader's skill alone).
    end_to_end: what the system would actually report: a feature counts
        only if the model also said the sentence is about the place.
    Micro scores count every stated (present/absent) label; per feature
    scores show where the data is too thin to say anything."""
    assert len(rows) == len(preds)
    about = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for r, p in zip(rows, preds):
        about[("t" if p.about == r["about"] else "f") + ("p" if p.about else "n")] += 1
    n = len(rows)
    about_scores = {
        "accuracy": round((about["tp"] + about["tn"]) / n, 3) if n else 0.0,
        "about_yes": _prf(about["tp"], about["fp"], about["fn"]),
        "about_no": _prf(about["tn"], about["fn"], about["fp"]),
    }

    def score(pairs):
        micro = {"tp": 0, "fp": 0, "fn": 0}
        per = {k: {lab: {"tp": 0, "fp": 0, "fn": 0} for lab in ("present", "absent")} for k in FEATURE_KEYS}
        for gold, pred in pairs:
            for k in FEATURE_KEYS:
                g, q = gold[k], pred[k]
                if q != "not_stated" and q == g:
                    micro["tp"] += 1
                    per[k][g]["tp"] += 1
                    continue
                if q != "not_stated":
                    micro["fp"] += 1
                    per[k][q]["fp"] += 1
                if g != "not_stated":
                    micro["fn"] += 1
                    per[k][g]["fn"] += 1
        return {"micro": _prf(**micro),
                "per_feature": {k: {lab: _prf(**c) for lab, c in v.items()} for k, v in per.items()}}

    none = {k: "not_stated" for k in FEATURE_KEYS}
    given = [(r["labels"], p.raw_labels or p.labels) for r, p in zip(rows, preds) if r["about"]]
    e2e = [(r["labels"] if r["about"] else none, p.labels) for r, p in zip(rows, preds)]
    return {"n_sentences": n, "about": about_scores,
            "features_given_about": score(given), "end_to_end": score(e2e)}


def choose_epoch(history: list[dict]) -> dict:
    """The epoch count to deploy, from cross-validation only. Validation F1
    jumps around from epoch to epoch on 400 sentences (Dec 11: 0.685, 0.746,
    0.697, 0.735, 0.737, 0.743), and taking the single best picked a lucky
    spike at 2 epochs whose test F1 was 0.70. So each epoch is judged by the
    mean of itself and its neighbours: a stable region, not a spike. Ties go
    to its own score, then to fewer epochs."""
    scores = {h["epoch"]: h["validation_f1"] for h in history}

    def smoothed(e: int) -> float:
        near = [scores[k] for k in (e - 1, e, e + 1) if k in scores]
        return sum(near) / len(near)

    return max(history, key=lambda h: (round(smoothed(h["epoch"]), 4), h["validation_f1"], -h["epoch"]))


def place_folds(rows: list[dict], k: int = 4, seed: int = 11) -> list[list[dict]]:
    """Cross-validation folds of whole PLACES (a place's sentences are never
    split between training and validation). Places with many off-topic
    sentences are dealt out first, so every fold gets some "not about" rows."""
    by_place: dict[str, list[dict]] = {}
    for r in rows:
        by_place.setdefault(r["place_key"], []).append(r)
    keys = sorted(by_place)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda key: -sum(not r["about"] for r in by_place[key]))
    folds: list[list[dict]] = [[] for _ in range(k)]
    for key in keys:
        min(folds, key=len).extend(by_place[key])
    return folds
