"""
The orchestrator: evidence -> agents -> score -> stored assessment.

The agents are coordinated by a LangGraph state graph (build_graph):

    START ─┬─> text analysis ──┐
           ├─> image analysis ─┼─> fusion & scoring ─> guideline RAG ─> low score? ─┬─> recommendation ─> END
           └─> user feedback ──┘                                                     └─> no recommendation ─> END

  * Text, image and user-feedback analysis run as parallel branches; their
    observations are merged by the graph state's reducer (list append).
  * After scoring and the guideline explanations, a conditional edge sends a
    place that scores below RECOMMEND_BELOW (60) to the Recommendation agent,
    which looks for more accessible places nearby and, if none is stored
    yet, asks the Place Discovery agent to find and assess some.
  * Every node records an AgentStep (status, seconds, detail): the report's
    agent timeline.

`run_pipeline` runs the graph without a database (the recommendation node
then does nothing). `assess_location` adds evidence collection, caching and
storage, and gives the graph the database session.

Principles
  * A failing agent never fails the assessment. It becomes a warning, the
    other agents' evidence is still used, and the report is marked
    incomplete (and therefore never served from cache, so a retry re-runs
    the missing parts).
  * Teammate agents (image analysis, RAG) are imported lazily, so a missing
    heavy dependency in their code cannot stop the app from starting.
  * Explanations are only kept when they carry guideline citations; an
    ungrounded explanation is worse than none.
"""

import math
import operator
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from app.agents.contracts import (
    Claim,
    ImageAnalysisInput,
    ImageAnalysisOutput,
    LocationResolutionOutput,
    Observation,
    OSMTag,
    RAGVerificationInput,
    RAGVerificationOutput,
    ScoringInput,
    TextAnalysisInput,
    EvidenceSentence,
)
from app.agents.scoring import score_location
from app.agents.text_analysis import analyze_text, observations_from_osm
from app.features import DETECTED, FEATURES, NOT_DETECTED, NOT_VERIFIED
from app.models import Assessment, Evidence, Location
from app.schemas import (AgentStep, AssessmentReport, AssessmentResponse, EvidenceSummary, PlaceSummary,
                         RecommendationOutcome)
from app.services import evidence as evidence_service
from app.services.errors import ServiceError
from app.services.location_store import get_location, to_output

# Stored assessments and evidence older than this are redone.
MAX_AGE = timedelta(days=30)

# Bump when the pipeline changes what it concludes; older stored
# assessments are then redone instead of served from cache.
PIPELINE_VERSION = "5-langgraph"

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def pipeline_version() -> str:
    """PIPELINE_VERSION plus a stamp of each trained model in use: retraining
    the text or photo model makes every stored assessment stale, so they are
    redone (from the stored evidence) instead of served from cache."""
    parts = [PIPELINE_VERSION]
    for name, meta in (("text", MODELS_DIR / "text_nli" / "meta.json"), ("photo", MODELS_DIR / "yolo" / "meta.json")):
        if meta.exists():
            parts.append(f"{name}-{int(meta.stat().st_mtime)}")
    return "+".join(parts)


RECOMMEND_BELOW = 60.0           # a score under this triggers the Recommendation agent
RECOMMEND_RADIUS_KM = 5.0
DISCOVERY_RADIUS_KM = 3.0
DISCOVERY_ASSESS = 2             # places the discovery agent assesses when nothing stored is better

DEFAULT_IMAGE_CONFIDENCE = 0.5   # detector gave a verdict but no confidence


# ── agent adapters (lazy imports; tests replace these) ───────────────────

def _analyze_images(agent_input: ImageAnalysisInput) -> ImageAnalysisOutput:
    from app.agents.image_analysis import analyze_images
    return analyze_images(agent_input)


def _verify_against_guidelines(agent_input: RAGVerificationInput) -> RAGVerificationOutput:
    from app.agents.rag_verification import verify_against_guidelines
    return verify_against_guidelines(agent_input)


# ── helpers ──────────────────────────────────────────────────────────────

def image_observations(output: ImageAnalysisOutput) -> list[Observation]:
    """Image findings -> Observations. `detected=None` means "not verified"
    and produces nothing: no evidence is never turned into a finding."""
    result = []
    for key, finding in output.features.items():
        if key not in FEATURES or finding.detected is None:
            continue
        confidence = finding.confidence
        if confidence is None or not math.isfinite(confidence):
            confidence = DEFAULT_IMAGE_CONFIDENCE
        method = finding.detection_method or "image model"
        refs = ", ".join(finding.source_images[:2]) or "no image reference"
        if finding.descriptions:
            refs = f"{finding.descriptions[0]} ({refs})"
        result.append(Observation(
            feature=key,
            status=DETECTED if finding.detected else NOT_DETECTED,
            confidence=min(1.0, max(0.0, confidence)),
            source="image",
            evidence=f"{method}: {refs}",
        ))
    return result


def claims_from_scoring(scoring) -> list[Claim]:
    return [
        Claim(
            feature=f.feature,
            status=f.status if f.status in (DETECTED, NOT_DETECTED) else NOT_VERIFIED,
            confidence=f.probability,
        )
        for f in scoring.features
    ]


# ── the pipeline: a LangGraph state graph ───────────────────────────────

class PipelineState(TypedDict, total=False):
    location: LocationResolutionOutput
    location_db_id: str | None
    osm_tags: list[OSMTag]
    image_urls: list[str]
    text_snippets: list[str]
    sentences: list[EvidenceSentence]
    feedback_observations: list[Observation]
    reuse: dict | None                      # re-scoring: the last assessment's analysis results, not re-run
    allow_recommend: bool
    allow_discovery: bool
    # written by the agents (the three lists are merged across parallel branches)
    observations: Annotated[list[Observation], operator.add]
    warnings: Annotated[list[str], operator.add]
    trace: Annotated[list[AgentStep], operator.add]
    sentences_read: int
    photos: list
    scoring: Any
    explanations: list
    recommendation: Any


def _step(agent: str, started: float, status: str = "ok", detail: str = "") -> list[AgentStep]:
    return [AgentStep(agent=agent, status=status, seconds=round(time.time() - started, 2), detail=detail)]


def node_text(state: PipelineState) -> dict:
    t0 = time.time()
    reuse = state.get("reuse")
    if reuse is not None:
        obs = [o for o in reuse["observations"] if o.source in ("osm", "text")]
        return {"observations": obs, "sentences_read": reuse.get("sentences_read", 0),
                "trace": _step("Text analysis", t0, "skipped", f"reused {len(obs)} findings from the last assessment")}
    location = state["location"]
    try:
        result = analyze_text(TextAnalysisInput(
            location_id=location.location_id, location_name=location.name, category=location.category,
            osm_tags=state.get("osm_tags", []), text_snippets=state.get("text_snippets", []),
            sentences=state.get("sentences", []),
        ))
    except Exception as e:
        obs = observations_from_osm(state.get("osm_tags", []))
        return {"observations": obs, "warnings": [f"text analysis failed ({e}); only OpenStreetMap tags were used"],
                "trace": _step("Text analysis", t0, "failed", str(e)[:120])}
    n_text = sum(o.source == "text" for o in result.observations)
    return {"observations": list(result.observations), "warnings": list(result.warnings),
            "sentences_read": result.sentences_read,
            "trace": _step("Text analysis", t0, "ok", f"{result.sentences_read} sentences read, {n_text} findings "
                                                      f"from text, {len(result.observations) - n_text} from map tags")}


def node_images(state: PipelineState) -> dict:
    t0 = time.time()
    reuse = state.get("reuse")
    if reuse is not None:
        obs = [o for o in reuse["observations"] if o.source == "image"]
        return {"observations": obs, "photos": reuse.get("photos", []),
                "trace": _step("Image analysis", t0, "skipped", f"reused {len(obs)} findings from the last assessment")}
    urls = state.get("image_urls", [])
    if not urls:
        return {"photos": [], "trace": _step("Image analysis", t0, "skipped", "no photos of this place")}
    location = state["location"]
    try:
        result = _analyze_images(ImageAnalysisInput(location_id=location.location_id, location_name=location.name,
                                                    image_urls=urls))
    except Exception as e:
        return {"photos": [], "warnings": [f"image analysis skipped: {e}"],
                "trace": _step("Image analysis", t0, "failed", str(e)[:120])}
    obs = image_observations(result)
    kept = sum(p.kept for p in result.photos) if result.photos else result.processed_image_count
    return {"observations": obs, "photos": result.photos,
            "trace": _step("Image analysis", t0, "ok", f"{kept} photos analysed, {len(obs)} findings")}


def node_feedback(state: PipelineState) -> dict:
    t0 = time.time()
    obs = list(state.get("feedback_observations") or [])
    if not obs:
        return {"trace": _step("User feedback", t0, "skipped", "no user reports for this place")}
    return {"observations": obs, "trace": _step("User feedback", t0, "ok", f"{len(obs)} user reports")}


def node_score(state: PipelineState) -> dict:
    t0 = time.time()
    location = state["location"]
    scoring = score_location(ScoringInput(location_id=location.location_id, category=location.category,
                                          observations=state.get("observations", [])))
    return {"scoring": scoring, "warnings": list(scoring.warnings),
            "trace": _step("Evidence fusion & scoring", t0, "ok",
                           f"{scoring.overall_score:.0f}/100, confidence {scoring.confidence_score:.0f}% "
                           f"({scoring.evidence_level} evidence)")}


def node_guidelines(state: PipelineState) -> dict:
    t0 = time.time()
    location = state["location"]
    try:
        rag = _verify_against_guidelines(RAGVerificationInput(
            location_id=location.location_id, category=location.category,
            claims=claims_from_scoring(state["scoring"]),
        ))
    except Exception as e:
        return {"explanations": [], "warnings": [f"guideline verification skipped: {e}"],
                "trace": _step("Guideline RAG", t0, "failed", str(e)[:120])}
    explanations = [e for e in rag.explanations if e.feature in FEATURES and e.citations]
    return {"explanations": explanations,
            "trace": _step("Guideline RAG", t0, "ok", f"{len(explanations)} explanations with clause citations")}


def needs_alternatives(state: PipelineState) -> str:
    """The conditional edge: low score -> look for something better."""
    return "recommend" if state["scoring"].overall_score < RECOMMEND_BELOW else "no_recommendation"


def node_no_recommendation(state: PipelineState) -> dict:
    s = state["scoring"]
    return {"recommendation": RecommendationOutcome(
        triggered=False, reason=f"score {s.overall_score:.0f} is not below {RECOMMEND_BELOW:.0f}: no alternatives needed"),
        "trace": _step("Recommendation", time.time(), "skipped", f"score {s.overall_score:.0f} ≥ {RECOMMEND_BELOW:.0f}")}


def node_recommend(state: PipelineState, config) -> dict:
    t0 = time.time()
    s = state["scoring"]
    db = ((config or {}).get("configurable") or {}).get("db")
    reason = f"score {s.overall_score:.0f} is below {RECOMMEND_BELOW:.0f}"
    if db is None or not state.get("location_db_id") or not state.get("allow_recommend", True):
        return {"recommendation": RecommendationOutcome(triggered=True, reason=reason + " (not searched: no database)"),
                "trace": _step("Recommendation", t0, "skipped", "no database in this run")}
    from app.services import recommendation as rec       # late import: it imports this module lazily too
    loc = state["location"]
    target = PlaceSummary(location_id=state["location_db_id"], name=loc.name, category=loc.category,
                          latitude=loc.latitude, longitude=loc.longitude, address=loc.address,
                          overall_score=s.overall_score, confidence_score=s.confidence_score,
                          evidence_level=s.evidence_level, verified_features=s.verified_features,
                          barrier_features=s.barrier_features, category_scores=s.category_scores)
    found = rec.find_alternatives(db, state["location_db_id"], RECOMMEND_RADIUS_KM, limit=3, target=target)
    alternatives, discovered, assessed, note = found.alternatives, 0, [], ""
    if not alternatives and state.get("allow_discovery", True):
        try:
            d = rec.discover_alternatives(db, state["location_db_id"], DISCOVERY_RADIUS_KM, DISCOVERY_ASSESS,
                                          target=target)
            alternatives, discovered, assessed = d.alternatives.alternatives[:3], d.found, d.assessed
        except ServiceError as e:
            note = f"; discovery failed: {e.detail}"
    detail = (f"{len(alternatives)} better places within {RECOMMEND_RADIUS_KM:g} km"
              + (f"; discovery found {discovered}, assessed {len(assessed)}" if discovered else "") + note)
    return {"recommendation": RecommendationOutcome(triggered=True, reason=reason + note, alternatives=alternatives,
                                                    discovered=discovered, assessed=assessed),
            "trace": _step("Recommendation", t0, "ok", detail)}


def build_graph():
    g = StateGraph(PipelineState)
    g.add_node("text_analysis", node_text)
    g.add_node("image_analysis", node_images)
    g.add_node("user_feedback", node_feedback)
    g.add_node("scoring", node_score)
    g.add_node("guidelines", node_guidelines)
    g.add_node("recommend", node_recommend)
    g.add_node("no_recommendation", node_no_recommendation)
    for branch in ("text_analysis", "image_analysis", "user_feedback"):
        g.add_edge(START, branch)
    g.add_edge(["text_analysis", "image_analysis", "user_feedback"], "scoring")     # waits for all three
    g.add_edge("scoring", "guidelines")
    g.add_conditional_edges("guidelines", needs_alternatives, ["recommend", "no_recommendation"])
    g.add_edge("recommend", END)
    g.add_edge("no_recommendation", END)
    return g.compile()


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_pipeline(
    location: LocationResolutionOutput,
    osm_tags: list[OSMTag],
    image_urls: list[str],
    text_snippets: list[str],
    collected_at: datetime | None = None,
    source_status: dict[str, str] | None = None,
    sentences: list[EvidenceSentence] | None = None,
    feedback_observations: list[Observation] | None = None,
    db: Session | None = None,
    location_db_id: str | None = None,
    allow_recommend: bool = True,
    allow_discovery: bool = True,
    trace: list[AgentStep] | None = None,
    reuse: dict | None = None,
    progress=None,
) -> AssessmentReport:
    """progress(AgentStep): called as each agent starts ("running") and
    finishes, for the live timeline in the app (the graph is streamed)."""
    sentences = sentences or []
    source_status = source_status or {}
    # A source that FAILED is different from one that found nothing: it makes
    # the report incomplete (so it is not cached and a retry re-collects it).
    warnings: list[str] = [
        f"evidence source '{source}' {status}"
        for source, status in source_status.items() if status.startswith("unavailable")
    ]
    inputs = {"location": location, "location_db_id": location_db_id, "osm_tags": osm_tags, "image_urls": image_urls,
              "text_snippets": text_snippets, "sentences": sentences, "feedback_observations": feedback_observations or [],
              "allow_recommend": allow_recommend, "allow_discovery": allow_discovery, "reuse": reuse,
              "observations": [], "warnings": warnings, "trace": list(trace or [])}
    config = {"configurable": {"db": db}}
    if progress is None:
        state = get_graph().invoke(inputs, config=config)
    else:
        state = _stream(inputs, config, progress)
    warnings = state["warnings"]
    return AssessmentReport(
        location=location,
        scoring=state["scoring"],
        observations=state["observations"],
        explanations=state.get("explanations", []),
        evidence=EvidenceSummary(
            osm_tag_count=len(osm_tags), image_count=len(image_urls),
            snippet_count=len(text_snippets), sentence_count=len(sentences),
            sentences_read=state.get("sentences_read", 0), collected_at=collected_at,
            sources=source_status,
        ),
        warnings=warnings,
        complete=not warnings,
        generated_at=datetime.utcnow(),
        pipeline_version=pipeline_version(),
        photos=state.get("photos", []),
        trace=state["trace"],
        recommendation=state.get("recommendation"),
    )


# What starts when a step finishes (for the live timeline).
PARALLEL_AGENTS = ("Text analysis", "Image analysis", "User feedback")
STARTS_NEXT = {"Evidence fusion & scoring": "Guideline RAG", "Guideline RAG": "Recommendation"}
RUNNING_DETAIL = {
    "Text analysis": "the fine-tuned DeBERTa model is reading every sentence",
    "Image analysis": "downloading photos; CLIP scene check, then our YOLOv8 model",
    "User feedback": "collecting visitor reports",
    "Guideline RAG": "BM25 + MiniLM retrieval, cross-encoder re-ranking, verbatim clause quotes",
    "Recommendation": "looking for more accessible places nearby (PostGIS, OpenStreetMap discovery)",
}


def _running(agent: str) -> AgentStep:
    return AgentStep(agent=agent, status="running", detail=RUNNING_DETAIL.get(agent, ""))


def _stream(inputs: dict, config: dict, progress) -> dict:
    """graph.invoke, but each agent's step is reported the moment it finishes."""
    for agent in PARALLEL_AGENTS:
        progress(_running(agent))
    state = None
    for mode, chunk in get_graph().stream(inputs, config=config, stream_mode=["updates", "values"]):
        if mode == "values":
            state = chunk
            continue
        for update in (chunk or {}).values():
            for step in (update or {}).get("trace", []) if isinstance(update, dict) else []:
                progress(step)
                if step.agent in STARTS_NEXT:
                    progress(_running(STARTS_NEXT[step.agent]))
    return state


# ── database side: caching and storage ───────────────────────────────────

def _is_fresh(created_at: datetime | None) -> bool:
    return created_at is not None and datetime.utcnow() - created_at < MAX_AGE


def _respond(row: Assessment, cached: bool) -> AssessmentResponse:
    from app.services.summary import summary_sentence
    report = AssessmentReport.model_validate(row.report)
    return AssessmentResponse(**report.model_dump(), assessment_id=row.id, cached=cached,
                              summary=summary_sentence(report))


def latest_assessment(db: Session, location_id: str) -> Assessment | None:
    return (
        db.query(Assessment)
        .filter(Assessment.location_id == location_id)
        .order_by(Assessment.created_at.desc(), Assessment.id.desc())
        .first()
    )


def _usable_cached_assessment(db: Session, location_id: str) -> Assessment | None:
    """Latest COMPLETE assessment, if still fresh and not made stale by
    evidence collected after it."""
    row = (
        db.query(Assessment)
        .filter(Assessment.location_id == location_id, Assessment.complete.is_(True))
        .order_by(Assessment.created_at.desc(), Assessment.id.desc())
        .first()
    )
    if row is None or not _is_fresh(row.created_at):
        return None
    if (row.report or {}).get("pipeline_version") != pipeline_version():
        return None                                 # made by an older pipeline
    newer_evidence = (
        db.query(Evidence.id)
        .filter(Evidence.location_id == location_id, Evidence.created_at > row.created_at)
        .first()
    )
    return None if newer_evidence else row


def assess_location(db: Session, location: Location, refresh: bool = False, recommend: bool = True,
                    progress=None) -> AssessmentResponse:
    """recommend=False: no automatic search for alternatives (used when the
    discovery agent assesses a neighbour, so it cannot recurse)."""
    from app.services.feedback import feedback_observations, list_feedback
    if not refresh:
        cached = _usable_cached_assessment(db, location.id)
        if cached is not None:
            if progress:
                progress(AgentStep(agent="Stored assessment", status="ok",
                                   detail="assessed earlier with the current models: shown from the database "
                                          "(tick 'Fresh evidence' to run every agent again)"))
            return _respond(cached, cached=True)

    # Reuse stored evidence unless asked to refresh or it has gone stale, so
    # retrying after a transient failure does not re-scrape the web.
    t0 = time.time()
    evidence = evidence_service.latest_evidence(db, location.id)
    reused = not (refresh or evidence is None or not _is_fresh(evidence.created_at)
                  or not evidence_service.is_reusable(evidence))
    if not reused:
        if progress:
            progress(AgentStep(agent="Web evidence retrieval", status="running",
                               detail="OpenStreetMap tags, Google results (Serper), the pages behind them, "
                                      "the official website, Wikimedia Commons and image-search photos"))
        evidence = (evidence_service.collect_evidence(db, location, progress=lambda message: progress(AgentStep(
            agent="Web evidence retrieval", status="running", detail=message)))
            if progress else evidence_service.collect_evidence(db, location))
    sentences = evidence_service.stored_sentences(evidence)
    step = AgentStep(agent="Web evidence retrieval", status="ok", seconds=round(time.time() - t0, 2),
                     detail=("reused stored evidence; " if reused else "")
                     + f"{len(evidence.osm_tags or [])} map tags, {len(evidence.text_snippets or [])} snippets, "
                       f"{len(sentences)} page/website sentences, {len(evidence.image_urls or [])} photos")
    if progress:
        progress(step)

    report = run_pipeline(
        to_output(location),
        osm_tags=[OSMTag.model_validate(t) for t in (evidence.osm_tags or [])],
        image_urls=evidence.image_urls or [],
        text_snippets=evidence.text_snippets or [],
        collected_at=evidence.created_at,
        source_status=evidence.source_status or {},
        sentences=sentences,
        feedback_observations=feedback_observations(list_feedback(db, location.id)),
        db=db,
        location_db_id=location.id,
        allow_recommend=recommend,
        trace=[step],
        progress=progress,
    )

    row = Assessment(
        location_id=location.id,
        overall_score=report.scoring.overall_score,
        confidence_score=report.scoring.confidence_score,
        complete=report.complete,
        report=report.model_dump(mode="json"),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return _respond(row, cached=False)


def rescore(db: Session, location: Location) -> AssessmentResponse:
    """After a visitor report: score again from the last assessment's findings
    plus every visitor report. No web search and no models: seconds, not a
    minute. Stored as a new assessment (the history keeps the old one)."""
    from app.services.feedback import feedback_observations, list_feedback
    row = latest_assessment(db, location.id)
    if row is None:
        return assess_location(db, location)
    prior = AssessmentReport.model_validate(row.report)
    t0 = time.time()
    report = run_pipeline(
        to_output(location), osm_tags=[], image_urls=[], text_snippets=[],
        collected_at=prior.evidence.collected_at, source_status=prior.evidence.sources,
        feedback_observations=feedback_observations(list_feedback(db, location.id)),
        db=db, location_db_id=location.id, allow_discovery=False,
        reuse={"observations": [o for o in prior.observations if o.source != "user"], "photos": prior.photos,
               "sentences_read": prior.evidence.sentences_read},
        trace=[AgentStep(agent="Web evidence retrieval", status="skipped", seconds=round(time.time() - t0, 2),
                         detail="re-scoring after a visitor report: evidence of the last assessment reused")],
    )
    report.evidence = prior.evidence
    new = Assessment(location_id=location.id, overall_score=report.scoring.overall_score,
                     confidence_score=report.scoring.confidence_score, complete=report.complete,
                     report=report.model_dump(mode="json"))
    db.add(new)
    db.commit()
    db.refresh(new)
    return _respond(new, cached=False)


def stored_assessment(db: Session, location_id: str) -> AssessmentResponse:
    get_location(db, location_id)
    row = latest_assessment(db, location_id)
    if row is None:
        raise ServiceError(404, f"No assessment yet for {location_id!r}; POST /locations/{location_id}/assess first")
    return _respond(row, cached=True)
