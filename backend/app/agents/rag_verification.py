"""
RAG Verification Agent: guideline-grounded explanations, no LLM.

For every feature the scorer judged (detected / not detected / not
verified) it RETRIEVES the governing clauses of the Harmonised Guidelines
2021 and GENERATES a short explanation from them:

  Retrieval (app/agents/guidelines.py, HybridRetriever)
    section routing -> BM25 + MiniLM embeddings in pgvector -> reciprocal
    rank fusion -> cross-encoder re-ranking -> the top clauses.
  Extraction
    the clause sentence that best states a requirement for the feature
    (cross-encoder relevance + "shall / minimum / mm / 1:12" cues), quoted
    VERBATIM, so every number shown is the guideline's own.
  Generation by template
    one sentence for what our evidence says (present / absent / not
    verified; barriers such as stairs phrased the other way round) + the
    quoted requirement + what to check on site. Our evidence (map tags,
    web text, photos) can never measure a dimension, so an explanation
    never claims compliance.

Why no LLM: an LLM can invent a plausible clause or dimension; here an
explanation cannot contain anything the guideline does not say, and it
costs no API call. Grounding is by construction, not by checking.

Failures: no corpus -> RAGError (the orchestrator records a warning and
does not cache). If the embedding / re-ranking models or the pgvector
table are unavailable, retrieval falls back to BM25 (still grounded).
"""

from app.agents.contracts import (
    GroundedExplanation,
    GuidelineCitation,
    RAGVerificationInput,
    RAGVerificationOutput,
)
from app.agents.guidelines import (SOURCE_NAME, Clause, CorpusMissing, HybridRetriever, MemoryVectorStore,
                                   clause_text, get_index, requirement_sentences)
from app.features import DETECTED, FEATURES, NOT_DETECTED

CLAUSES_PER_FEATURE = 2
EXCERPT_CHARS = 300             # clause text stored with the citation
MAX_QUOTE_CHARS = 260


class RAGError(RuntimeError):
    pass


def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


# ── the retriever (built once) ────────────────────────────────────────────
_retriever = None


def build_retriever() -> HybridRetriever:
    """The best retriever this machine can run: pgvector if the table is
    built, else vectors in memory, else BM25 alone; re-ranking if the
    cross-encoder loads."""
    index = get_index()
    embedder = store = reranker = None
    try:
        from app.ml.embeddings import get_embedder
        embedder = get_embedder()
    except Exception:
        embedder = None
    if embedder is not None:
        try:
            from app.agents.guideline_store import PgVectorStore
            from app.database import engine
            store = PgVectorStore(engine)
        except Exception:
            vectors = embedder.encode([clause_text(c) for c in index.clauses])
            store = MemoryVectorStore([c.id for c in index.clauses], vectors)
    try:
        from app.ml.embeddings import get_reranker
        reranker = get_reranker()
    except Exception:
        reranker = None
    return HybridRetriever(index, embedder=embedder, store=store, reranker=reranker)


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = build_retriever()
    return _retriever


# ── templates ─────────────────────────────────────────────────────────────
NOUNS = {
    "accessible_entrance": "a step-free entrance",
    "stairs": "steps or stairs on the way in",
    "ramp": "a ramp",
    "lift_or_elevator_sign": "a lift",
    "handrail": "handrails",
    "accessible_toilet_sign": "an accessible restroom",
    "accessible_parking_sign": "accessible parking or a drop-off point",
    "pathway_obstruction": "obstructions on the path",
    "accessible_internal_movement": "room for wheelchair users to move around inside",
    "accessible_seating": "accessible seating or service counters",
}
assert set(NOUNS) == set(FEATURES)


def evidence_sentence(feature: str, status: str) -> str:
    noun = NOUNS[feature]
    if FEATURES[feature].polarity == "barrier":
        return {
            DETECTED: f"Our evidence reports {noun} at this place, a barrier for wheelchair users.",
            NOT_DETECTED: f"Our evidence reports no {noun} here.",
        }.get(status, f"We found no reliable evidence about {noun} here.")
    return {
        DETECTED: f"Our evidence indicates this place has {noun}.",
        NOT_DETECTED: f"Our evidence indicates this place lacks {noun}.",
    }.get(status, f"We found no reliable evidence about {noun} here.")


def check_sentence(feature: str, status: str) -> str:
    f = FEATURES[feature]
    if feature == "stairs" and status == DETECTED:
        return "A step-free alternative (ramp or lift) and the requirement above should be checked on site."
    if f.polarity == "barrier" and status == DETECTED:
        return "The route should be checked on site and kept clear."
    if status == DETECTED:
        return "Our sources cannot measure it, so whether it meets this should be checked on site."
    if status == NOT_DETECTED:
        return "Its absence matters because the guideline expects it."
    return "This should be checked on site."


# What the QUOTED sentence should answer (more specific than the retrieval query).
REQUIREMENT_QUERIES = {
    "accessible_entrance": "accessible entrance must be step free level or ramped with clear door width",
    "stairs": "steps or staircase must have handrails and an alternative ramp or lift for wheelchair users",
    "ramp": "ramp gradient should not be steeper than 1:12 with minimum clear width",
    "lift_or_elevator_sign": "lift car minimum internal size and clear door width for a wheelchair user",
    "handrail": "handrails on both sides at the required height",
    "accessible_toilet_sign": "accessible toilet for wheelchair users minimum size turning space grab bars",
    "accessible_parking_sign": "accessible car parking bay reserved near the entrance minimum width",
    "pathway_obstruction": "access route clear width free of obstructions",
    "accessible_internal_movement": "corridor minimum clear width for wheelchair users",
    "accessible_seating": "seating space for wheelchair users clear floor space at counters",
}
assert set(REQUIREMENT_QUERIES) == set(FEATURES)


def explain(feature: str, status: str, clauses: list[Clause], reranker=None) -> GroundedExplanation | None:
    picked = requirement_sentences(REQUIREMENT_QUERIES[feature], clauses, reranker, n=1)
    if not picked:
        return None
    quote, clause = picked[0]
    text = (f"{evidence_sentence(feature, status)} The guideline (clause {clause.id}) says: "
            f"“{_clip(quote, MAX_QUOTE_CHARS)}” {check_sentence(feature, status)}")
    cited = [clause] + [c for c in clauses if c.id != clause.id]
    return GroundedExplanation(feature=feature, explanation=text, citations=[_citation(c) for c in cited])


def _citation(c: Clause) -> GuidelineCitation:
    where = f", p.{c.page}" if c.page else ""
    return GuidelineCitation(
        clause=c.id,
        text_excerpt=_clip(c.text, EXCERPT_CHARS),
        source=f"{SOURCE_NAME}, {c.section} {c.title}{where}".replace("  ", " "),
    )


_requirements: dict = {}


def requirement(feature: str, category: str = "", retriever: HybridRetriever | None = None) -> dict | None:
    """The guideline's own requirement for one feature, quoted word for word:
    {"clause", "quote", "source"} (None when nothing fits). Used by the owner's
    "what to fix" list and the photo check. Cached per retriever."""
    if feature not in FEATURES:
        return None
    retriever = retriever or get_retriever()
    key = (id(retriever), feature, category)
    if key not in _requirements:
        clauses = retriever.for_feature(feature, category, CLAUSES_PER_FEATURE)
        picked = requirement_sentences(REQUIREMENT_QUERIES[feature], clauses, retriever.reranker, n=1) if clauses else []
        if picked:
            quote, clause = picked[0]
            _requirements[key] = {"clause": clause.id, "quote": _clip(quote, MAX_QUOTE_CHARS),
                                  "source": _citation(clause).source}
        else:
            _requirements[key] = None
    return _requirements[key]


# ── the agent ─────────────────────────────────────────────────────────────
def verify_against_guidelines(input: RAGVerificationInput, retriever: HybridRetriever | None = None) -> RAGVerificationOutput:
    try:
        retriever = retriever or get_retriever()
    except CorpusMissing as e:
        raise RAGError(str(e)) from e

    explanations: list[GroundedExplanation] = []
    done: set[str] = set()
    for claim in input.claims:
        if claim.feature not in FEATURES or claim.feature in done:
            continue
        done.add(claim.feature)
        clauses = retriever.for_feature(claim.feature, input.category, CLAUSES_PER_FEATURE)
        if not clauses:
            continue
        status = claim.status if claim.status in (DETECTED, NOT_DETECTED) else "not_verified"
        explanation = explain(claim.feature, status, clauses, retriever.reranker)
        if explanation is not None:
            explanations.append(explanation)
    return RAGVerificationOutput(location_id=input.location_id, explanations=explanations)
