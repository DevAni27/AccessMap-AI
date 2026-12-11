"""Assessment endpoints — the main thing the product does."""

import re
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.database import get_db
from app.features import DEFAULT_PROFILE, PROFILES
from app.schemas import AlternativesResponse, AssessmentResponse, AssessRequest, DiscoveryResponse, PlaceSummary
from app.services import assessment as assessment_service
from app.services import recommendation
from app.services.location_store import get_location, resolve_and_store

router = APIRouter(tags=["assessments"])


@router.post("/assess", response_model=AssessmentResponse)
def assess_by_name(body: AssessRequest, db: Session = Depends(get_db)):
    """One call from a place name to a full accessibility report: resolves
    and stores the place if new, collects evidence, analyses, scores.
    A complete earlier assessment is reused unless `refresh` is true."""
    resolved, _ = resolve_and_store(db, body.query)
    location = get_location(db, resolved.location_id)
    return assessment_service.assess_location(db, location, refresh=body.refresh)


@router.post("/assess/start")
def start_assessment(body: AssessRequest):
    """Like POST /assess, but returns at once with a job id; GET /assess/jobs/{id}
    shows each agent as it runs (the app's live timeline), then the result."""
    from app.services import jobs
    return {"job_id": jobs.start(body.query.strip(), body.refresh)}


@router.post("/locations/{location_id}/assess/start")
def start_location_assessment(location_id: str, refresh: bool = True, db: Session = Depends(get_db)):
    """Run every agent again for a stored place, live (fresh evidence by default)."""
    from app.services import jobs
    get_location(db, location_id)
    return {"job_id": jobs.start("", refresh, location_id=location_id)}


@router.get("/assess/jobs/{job_id}")
def assessment_job(job_id: str):
    from app.services import jobs
    return jobs.get(job_id)


@router.post("/locations/{location_id}/assess", response_model=AssessmentResponse)
def assess_location(location_id: str, refresh: bool = False, db: Session = Depends(get_db)):
    return assessment_service.assess_location(db, get_location(db, location_id), refresh=refresh)


@router.get("/locations/{location_id}/assessment", response_model=AssessmentResponse)
def get_latest_assessment(location_id: str, db: Session = Depends(get_db)):
    """The most recent stored assessment (complete or not), without running anything."""
    return assessment_service.stored_assessment(db, location_id)


class FeedbackIn(BaseModel):
    feature: str = Field(description="a feature key, e.g. 'ramp'")
    verdict: str = Field(pattern="^(present|absent)$", description="the place HAS it (present) or not (absent)")
    comment: str | None = Field(None, max_length=300)


class FeedbackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    feature: str
    verdict: str
    comment: str | None
    created_at: datetime


@router.post("/locations/{location_id}/feedback", response_model=AssessmentResponse)
def add_feedback(location_id: str, body: FeedbackIn, db: Session = Depends(get_db)):
    """A visitor's report about one feature. Stored, then the place is
    re-scored at once with it (returns the new assessment)."""
    from app.services import feedback as feedback_service
    feedback_service.add_feedback(db, location_id, body.feature, body.verdict, body.comment)
    return assessment_service.rescore(db, get_location(db, location_id))


@router.get("/locations/{location_id}/feedback", response_model=list[FeedbackOut])
def list_feedback(location_id: str, db: Session = Depends(get_db)):
    from app.services import feedback as feedback_service
    get_location(db, location_id)
    return feedback_service.list_feedback(db, location_id)


@router.get("/locations/{location_id}/report.pdf", response_class=Response,
            responses={200: {"content": {"application/pdf": {}}}})
def report_pdf(location_id: str, db: Session = Depends(get_db)):
    """The latest assessment as a PDF report (Report Generation agent: templates, no LLM)."""
    from app.services.report_pdf import build_pdf
    report = assessment_service.stored_assessment(db, location_id)
    alternatives = recommendation.find_alternatives(db, location_id, radius_km=10, limit=3).alternatives
    pdf = build_pdf(report, alternatives)
    name = re.sub(r"[^A-Za-z0-9]+", "-", report.location.name).strip("-") or "place"
    return Response(content=pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="AccessMap-{name}.pdf"'})


@router.get("/locations/{location_id}/alternatives", response_model=AlternativesResponse)
def get_alternatives(
    location_id: str,
    radius_km: float = Query(recommendation.DEFAULT_RADIUS_KM, gt=0, le=recommendation.MAX_RADIUS_KM),
    limit: int = Query(3, ge=1, le=10),
    better_only: bool = True,
    profile: str | None = Query(None, description="Rank for a mobility profile: wheelchair, walker or stroller"),
    db: Session = Depends(get_db),
):
    """Nearby places of the same category that are more accessible (by their
    stored assessments), best first, each with the reasons it is suggested."""
    return recommendation.find_alternatives(db, location_id, radius_km, limit, better_only, profile=profile)


@router.post("/locations/{location_id}/discover", response_model=DiscoveryResponse)
def discover_alternatives(
    location_id: str,
    radius_km: float = Query(3.0, gt=0, le=recommendation.DISCOVERY_MAX_RADIUS_KM),
    assess: int = Query(recommendation.DISCOVERY_ASSESS_LIMIT, ge=0, le=5),
    db: Session = Depends(get_db),
):
    """Find same-category places near this one in OpenStreetMap, store them,
    assess up to `assess` new ones (slow: about a minute each), then return
    the recommendations. Places found once stay stored for later searches."""
    return recommendation.discover_alternatives(db, location_id, radius_km, assess)


@router.get("/locations/{location_id}/fixes")
def improvement_plan(location_id: str, profile: str | None = None, db: Session = Depends(get_db)):
    """What the owner should fix first: each missing feature or barrier with the
    guideline's requirement and the score points it would add (for `profile`)."""
    from app.schemas import AssessmentReport
    from app.services.fixes import improvement_plan as plan
    if profile is not None and profile not in PROFILES:
        raise HTTPException(422, f"Unknown profile {profile!r}; choose from: {', '.join(PROFILES)}")
    get_location(db, location_id)
    row = assessment_service.latest_assessment(db, location_id)
    if row is None:
        raise HTTPException(404, "No assessment yet for this place")
    return plan(AssessmentReport.model_validate(row.report), profile)


class PhotoCheckIn(BaseModel):
    image_base64: str = Field(description="the photo (JPEG / PNG / WebP), base64-encoded")
    location_id: str | None = Field(None, description="with add_as_evidence: the place the photo shows")
    add_as_evidence: bool = False


MAX_UPLOAD_CHARS = 7_000_000          # about 5 MB of image once decoded


@router.post("/photo-check")
def photo_check(body: PhotoCheckIn, db: Session = Depends(get_db)):
    """Run the photo agent (quality check, CLIP scene filter, our YOLOv8) on one
    uploaded photo; each finding comes with the guideline's requirement. With
    add_as_evidence the findings become visitor reports for the place and it is
    re-scored. The photo itself is never stored."""
    import base64
    import binascii
    from app.agents import image_analysis
    from app.agents.rag_verification import requirement
    from app.features import FEATURES
    if len(body.image_base64) > MAX_UPLOAD_CHARS:
        raise HTTPException(413, "The photo is too large (5 MB at most)")
    try:
        data = base64.b64decode(body.image_base64.split(",", 1)[-1], validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(422, "image_base64 is not valid base64")
    location = get_location(db, body.location_id) if body.location_id else None
    try:
        result = image_analysis.check_photo(data)
    except image_analysis.ImageAnalysisError as e:
        raise HTTPException(503, f"The photo model is not available: {e}")
    category = location.category if location else ""
    findings = []
    for feature, (detected, confidence, what) in result["findings"].items():
        try:
            quote = requirement(feature, category)
        except Exception:
            quote = None
        findings.append({"feature": feature, "label": FEATURES[feature].label, "detected": detected,
                         "confidence": confidence, "what": what, "requirement": quote})
    out = {**{k: v for k, v in result.items() if k != "findings"},
           "detections": [d.model_dump() for d in result["detections"]], "findings": findings,
           "added_to": None, "assessment": None}
    if body.add_as_evidence and location is not None and findings:
        from app.services import feedback as feedback_service
        for f in findings:
            feedback_service.add_feedback(db, location.id, f["feature"], "present" if f["detected"] else "absent",
                                          f"visitor photo: {f['what']} ({f['confidence']:.0%})")
        out["added_to"] = location.name
        out["assessment"] = assessment_service.rescore(db, location).model_dump(mode="json")
    return out


@router.get("/places", response_model=list[PlaceSummary])
def list_places(category: str | None = None, profile: str | None = None, db: Session = Depends(get_db)):
    """Every stored place with the headline numbers of its latest assessment
    (best first for `profile`, default wheelchair; unassessed places last). For maps and lists."""
    if profile is not None and profile not in PROFILES:
        raise HTTPException(422, f"Unknown profile {profile!r}; choose from: {', '.join(PROFILES)}")
    return recommendation.list_places(db, category, profile)


@router.get("/profiles")
def list_profiles():
    """The mobility profiles a score can be computed for, with their category weights."""
    return [{"key": p.key, "label": p.label, "description": p.description, "weights": p.weights,
             "default": p.key == DEFAULT_PROFILE} for p in PROFILES.values()]
