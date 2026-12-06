"""
RAG Verification Agent.

For every feature the scorer judged (detected / not detected / not
verified), retrieves the governing clauses of the Harmonised Guidelines 2021
(app/agents/guidelines.py) and asks Gemini ONCE for a short explanation per
feature that is grounded in those clauses.

Grounding is enforced, not requested:
  * The model may only cite clause ids it was shown FOR THAT FEATURE;
    other ids are removed, and an explanation left with no valid citation
    is dropped.
  * Every number in an explanation (1:12, 1200 mm, 900, ...) must appear in
    the text of a clause it cites; otherwise the explanation is dropped.
    This blocks the classic RAG failure of inventing a plausible dimension.
  * The model is told our evidence cannot measure anything, so it must
    never claim compliance ("the ramp meets the 1:12 gradient"); it says
    what the guideline requires and what our evidence does / does not show.

Failures (corpus missing, Gemini down, unusable answer) raise RAGError; the
orchestrator turns that into a warning and does not cache the assessment.

No database access in this file (see contracts.py).
"""

import re

from app.agents.contracts import (
    GroundedExplanation,
    GuidelineCitation,
    RAGVerificationInput,
    RAGVerificationOutput,
)
from app.agents.guidelines import SOURCE_NAME, Clause, CorpusMissing, get_index
from app.features import DETECTED, FEATURES, NOT_DETECTED
from app.llm_client import LLMError, generate_json

CLAUSES_PER_FEATURE = 3
MAX_CLAUSE_CHARS = 700          # clause text shown to the model
EXCERPT_CHARS = 300             # clause text stored with the citation
MAX_EXPLANATION_CHARS = 450


class RAGError(RuntimeError):
    pass


_STATUS_WORDS = {
    DETECTED: "PRESENT according to our evidence",
    NOT_DETECTED: "ABSENT according to our evidence",
}


def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


def build_prompt(category: str, items: list[tuple[str, str, list[Clause]]]) -> str:
    blocks = []
    for feature, status, clauses in items:
        label = FEATURES[feature].label
        status_text = _STATUS_WORDS.get(status, "NOT VERIFIED (no reliable evidence either way)")
        clause_text = "\n".join(f'  [{c.id}] {c.title}: {_clip(c.text, MAX_CLAUSE_CHARS)}' for c in clauses)
        blocks.append(f"FEATURE {feature} ({label}) - {status_text}\n{clause_text}")
    joined = "\n\n".join(blocks)
    return f"""You explain an accessibility assessment of a {category} in Pune, India, using ONLY the guideline clauses given below (Harmonised Guidelines & Standards for Universal Accessibility in India 2021).

For EACH feature write 1-2 plain sentences (at most 60 words) that:
- state what the guideline requires for this feature, using only facts from that feature's clauses;
- relate it to our evidence: PRESENT -> say the feature was found and which requirement should still be checked on site; ABSENT -> say why its absence matters per the guideline; NOT VERIFIED -> say no evidence was found and what to check on site.
Rules:
- Never claim the place complies or fails a dimension: our evidence (map tags, web text, photos) cannot measure anything.
- Every number you write must be copied exactly from a clause you cite. Do not mention confidence values.
- "cites": the ids (in square brackets) of the clauses you used, chosen ONLY from that feature's own list.

{joined}

Return JSON only: {{"explanations": [{{"feature": "<key>", "explanation": "<text>", "cites": ["<clause id>"]}}]}}"""


_NUMBER = re.compile(r"\d+(?:[.:/]\d+)*")


def _numbers_are_grounded(explanation: str, clauses: list[Clause]) -> bool:
    source = " ".join(c.text + " " + c.title for c in clauses)
    source_numbers = {c.id for c in clauses}
    for n in _NUMBER.findall(source):
        source_numbers.add(n)
        source_numbers.update(re.split(r"[.:/]", n))   # "1:12" also grounds "1 in 12"
    return all(n in source_numbers for n in _NUMBER.findall(explanation))


def _citation(c: Clause) -> GuidelineCitation:
    where = f", p.{c.page}" if c.page else ""
    return GuidelineCitation(
        clause=c.id,
        text_excerpt=_clip(c.text, EXCERPT_CHARS),
        source=f"{SOURCE_NAME}, {c.section} {c.title}{where}".replace("  ", " "),
    )


def parse_answer(answer, shown: dict[str, list[Clause]]) -> tuple[list[GroundedExplanation], list[str]]:
    """Validated explanations + reasons for anything dropped."""
    if not isinstance(answer, dict) or not isinstance(answer.get("explanations"), list):
        raise RAGError("the model's answer has no 'explanations' list")
    kept: list[GroundedExplanation] = []
    dropped: list[str] = []
    done: set[str] = set()
    for item in answer["explanations"]:
        if not isinstance(item, dict):
            continue
        feature = item.get("feature")
        if feature not in shown or feature in done:
            continue
        text = " ".join(str(item.get("explanation") or "").split())
        cites = item.get("cites") if isinstance(item.get("cites"), list) else []
        by_id = {c.id: c for c in shown[feature]}
        used = [by_id[i] for i in dict.fromkeys(str(x) for x in cites) if i in by_id]
        if not text:
            dropped.append(f"{feature}: empty explanation")
            continue
        if not used:
            dropped.append(f"{feature}: no valid citation")
            continue
        if not _numbers_are_grounded(text, used):
            dropped.append(f"{feature}: a number is not in the cited clauses")
            continue
        done.add(feature)
        kept.append(GroundedExplanation(
            feature=feature,
            explanation=_clip(text, MAX_EXPLANATION_CHARS),
            citations=[_citation(c) for c in used],
        ))
    return kept, dropped


def verify_against_guidelines(input: RAGVerificationInput) -> RAGVerificationOutput:
    try:
        index = get_index()
    except CorpusMissing as e:
        raise RAGError(str(e)) from e

    items: list[tuple[str, str, list[Clause]]] = []
    for claim in input.claims:
        if claim.feature not in FEATURES or any(claim.feature == f for f, _, _ in items):
            continue
        clauses = index.for_feature(claim.feature, input.category, CLAUSES_PER_FEATURE)
        if clauses:
            items.append((claim.feature, claim.status, clauses))
    if not items:
        return RAGVerificationOutput(location_id=input.location_id, explanations=[])

    try:
        answer = generate_json(build_prompt(input.category, items))
    except LLMError as e:
        raise RAGError(f"explanation model failed: {e}") from e

    explanations, _dropped = parse_answer(answer, {f: c for f, _, c in items})
    order = {f: i for i, (f, _, _) in enumerate(items)}
    explanations.sort(key=lambda e: order[e.feature])
    return RAGVerificationOutput(location_id=input.location_id, explanations=explanations)
