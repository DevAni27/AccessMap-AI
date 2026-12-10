"""
Text Analysis Agent.

Turns the raw evidence collected by the Web Evidence agent into structured
Observations: "feature X is detected / not detected, with this confidence,
because of this sentence on this page".

Two layers, no LLM in either:
  1. OSM tags  -> fixed rules. A tag means what the OSM wiki says it means,
                  so mapping it is a lookup, not a judgement.
  2. Sentences -> our fine-tuned NLI text model (app/ml/text_model.py,
                  DeBERTa-v3 trained in Step 2): for every sentence, "is it
                  about THIS place?" and, if so, which features it states as
                  present or absent. The evidence of each observation is the
                  sentence itself and its source URL, so every claim can be
                  checked by a person.
                  If the model has not been trained on this machine, the
                  keyword rules (the Step 2 baseline) are used instead and a
                  warning says so.

Principles that matter downstream:
  * No evidence -> no Observation. Silence is "not verified", never "absent".
  * Contradictions are kept, not resolved here — Scoring decides.

No database access in this file (see contracts.py).
"""

import re

from app.agents.contracts import (
    Observation,
    OSMTag,
    TextAnalysisInput,
    TextAnalysisOutput,
)
from app.features import DETECTED, FEATURES, NOT_DETECTED

# ── Layer 1: OpenStreetMap tag rules ───────────────────────────────────────
# Meanings from the OSM wiki (Key:wheelchair): yes = stepless entry and
# stepless rooms; limited = an entry step of at most 7 cm but the important
# rooms stepless; no = stair-only access / a step over 7 cm. Confidence here
# is "how directly does the tag say this": 1.0 for a tag that names the
# feature itself, lower where the feature is inferred from the tag's definition.
#
# Tags we collect but deliberately do NOT score (shown in the report only):
# door:width (the wiki defines no unit), step_count, kerb, entrance,
# tactile_paving (not a mobility feature for this project).
_WHEELCHAIR_RULES: dict[str, list[tuple[str, str, float]]] = {
    "yes": [("accessible_entrance", DETECTED, 0.9),
            ("accessible_internal_movement", DETECTED, 0.8)],
    "designated": [("accessible_entrance", DETECTED, 0.6),
                   ("accessible_internal_movement", DETECTED, 0.6)],
    "limited": [("accessible_internal_movement", DETECTED, 0.6)],
    "no": [("accessible_entrance", NOT_DETECTED, 0.8),
           ("accessible_internal_movement", NOT_DETECTED, 0.7)],
}

# tag key -> feature, for tags whose value is simply yes / no
_YES_NO_TAGS = {
    "toilets:wheelchair": "accessible_toilet_sign",
    "ramp": "ramp",
    "ramp:wheelchair": "ramp",
    "handrail": "handrail",
}

_AUTOMATIC_DOOR_YES = {"yes", "button", "motion"}


def observations_from_osm(tags: list[OSMTag]) -> list[Observation]:
    observations: list[Observation] = []

    def add(feature: str, status: str, confidence: float, tag: OSMTag) -> None:
        observations.append(Observation(
            feature=feature, status=status, confidence=confidence,
            source="osm", evidence=f"{tag.key}={tag.value}",
        ))

    for tag in tags:
        value = tag.value.strip().lower()
        if tag.key == "wheelchair":
            for feature, status, confidence in _WHEELCHAIR_RULES.get(value, []):
                add(feature, status, confidence, tag)
        elif tag.key in _YES_NO_TAGS and value in ("yes", "no"):
            add(_YES_NO_TAGS[tag.key], DETECTED if value == "yes" else NOT_DETECTED, 1.0, tag)
        elif tag.key == "automatic_door" and value in _AUTOMATIC_DOOR_YES:
            add("accessible_internal_movement", DETECTED, 0.5, tag)  # helps, but says nothing about steps

    return observations


# ── Layer 2: web sentences via the text model ────────────────────────────
MAX_SENTENCES = 120          # per place, accessibility candidates first
MIN_CHARS, MAX_CHARS = 20, 600
MAX_QUOTES_PER_CLAIM = 3     # shown in the report; Scoring counts a claim once
MIN_CONFIDENCE = 0.3
# A review site's poll printed as text: "Is it easily accessible with a
# wheelchair? No So-so. Definitely!" lists the answer OPTIONS, not an answer,
# yet reads like "No". (COEP lost 7 points to exactly this snippet.)
POLL_OPTIONS = re.compile(r"\?\s+(?:Yes|No|So-so|Maybe|Definitely)[.!]?\s+(?:Yes|No|So-so|Maybe|Definitely)\b")

_reader = None               # the loaded model (loading takes a few seconds, so once)


class KeywordReader:
    """Fallback when no trained model exists: the Step 2 keyword baseline."""
    name = "keyword rules"

    def read(self, place_name: str, category: str, sentences: list[dict]) -> list:
        from app.ml.text_model import SentenceFinding
        from app.ml.text_tasks import keyword_predict
        found = []
        for s in sentences:
            p = keyword_predict({"place_name": place_name, "text": s["text"], "source": s.get("source", "")})
            if p.about:
                found.append(SentenceFinding(s["text"], s.get("source", ""), s.get("url", ""), 1.0,
                                             {k: {"label": v, "confidence": 0.6}
                                              for k, v in p.labels.items() if v != "not_stated"}))
        return found


def get_reader():
    """The trained text model, or the keyword fallback (with the reason)."""
    global _reader
    if _reader is None:
        try:
            from app.ml.text_model import TextAccessModel
            _reader = TextAccessModel()
            _reader.name = f"text model ({_reader.meta.get('kind', '?')}, {_reader.meta.get('base_model', '?')})"
            _reader.fallback_reason = ""
        except (FileNotFoundError, ImportError, OSError) as e:
            _reader = KeywordReader()
            _reader.fallback_reason = (f"text model unavailable ({type(e).__name__}: {str(e)[:120]}); "
                                       "keyword rules were used instead")
    return _reader


def select_sentences(input: TextAnalysisInput) -> list[dict]:
    """Snippets + sentences, cleaned and de-duplicated; sentences that use an
    accessibility word first (the others can still say "it is wheelchair
    friendly" in other words, so a few are kept), capped."""
    from app.ml.text_dataset import CANDIDATE_WORDS
    raw = [{"text": t, "source": "search snippet", "url": "", "context": ""} for t in input.text_snippets]
    raw += [s.model_dump() for s in input.sentences]
    seen, first, rest = set(), [], []
    for s in raw:
        text = " ".join(str(s["text"] or "").split())
        if not MIN_CHARS <= len(text) <= MAX_CHARS or text.casefold() in seen or POLL_OPTIONS.search(text):
            continue
        seen.add(text.casefold())
        item = {**s, "text": text}
        (first if CANDIDATE_WORDS.search(text) else rest).append(item)
    return (first + rest)[:MAX_SENTENCES]


def observations_from_sentences(findings) -> list[Observation]:
    observations = []
    for f in findings:
        for feature, finding in f.features.items():
            if feature not in FEATURES or finding["confidence"] < MIN_CONFIDENCE:
                continue
            observations.append(Observation(
                feature=feature,
                status=DETECTED if finding["label"] == "present" else NOT_DETECTED,
                confidence=min(1.0, float(finding["confidence"])),
                source="text",
                evidence=f.text,
                source_url=f.url or None,
            ))
    return observations


def _deduplicate(observations: list[Observation]) -> list[Observation]:
    """Per claim (feature + status + source) keep the most confident few,
    and never the same sentence twice. Opposite statuses for one feature
    are both kept on purpose (Scoring weighs contradictions)."""
    groups: dict[tuple[str, str, str], list[Observation]] = {}
    for obs in observations:
        groups.setdefault((obs.feature, obs.status, obs.source), []).append(obs)
    kept = []
    for group in groups.values():
        seen: set[str] = set()
        for obs in sorted(group, key=lambda o: -o.confidence):
            if obs.evidence not in seen and len(seen) < MAX_QUOTES_PER_CLAIM:
                seen.add(obs.evidence)
                kept.append(obs)
    order = list(FEATURES)
    return sorted(kept, key=lambda o: (order.index(o.feature), o.source, o.status, -o.confidence))


def analyze_text(input: TextAnalysisInput, reader=None) -> TextAnalysisOutput:
    observations = observations_from_osm(input.osm_tags)
    warnings: list[str] = []

    sentences = select_sentences(input)
    if sentences:
        reader = reader or get_reader()
        if getattr(reader, "fallback_reason", ""):
            warnings.append(reader.fallback_reason)
        observations += observations_from_sentences(reader.read(input.location_name, input.category, sentences))

    return TextAnalysisOutput(
        location_id=input.location_id,
        observations=_deduplicate(observations),
        warnings=warnings,
        sentences_read=len(sentences),
    )


if __name__ == "__main__":
    # Offline check of the OSM layer: python -m app.agents.text_analysis
    demo = analyze_text(TextAnalysisInput(
        location_id="loc_demo", location_name="Demo", category="mall",
        osm_tags=[OSMTag(key="wheelchair", value="yes"), OSMTag(key="ramp", value="yes")],
    ))
    print(demo.model_dump_json(indent=2))
