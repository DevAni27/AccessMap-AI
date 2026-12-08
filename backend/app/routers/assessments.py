"""Assessment endpoints — the main thing the product does."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.database import get_db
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


@router.post("/locations/{location_id}/assess", response_model=AssessmentResponse)
def assess_location(location_id: str, refresh: bool = False, db: Session = Depends(get_db)):
    return assessment_service.assess_location(db, get_location(db, location_id), refresh=refresh)


@router.get("/locations/{location_id}/assessment", response_model=AssessmentResponse)
def get_latest_assessment(location_id: str, db: Session = Depends(get_db)):
    """The most recent stored assessment (complete or not), without running anything."""
    return assessment_service.stored_assessment(db, location_id)


@router.get("/locations/{location_id}/alternatives", response_model=AlternativesResponse)
def get_alternatives(
    location_id: str,
    radius_km: float = Query(recommendation.DEFAULT_RADIUS_KM, gt=0, le=recommendation.MAX_RADIUS_KM),
    limit: int = Query(3, ge=1, le=10),
    better_only: bool = True,
    db: Session = Depends(get_db),
):
    """Nearby places of the same category that are more accessible (by their
    stored assessments), best first, each with the reasons it is suggested."""
    return recommendation.find_alternatives(db, location_id, radius_km, limit, better_only)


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


@router.get("/places", response_model=list[PlaceSummary])
def list_places(category: str | None = None, db: Session = Depends(get_db)):
    """Every stored place with the headline numbers of its latest assessment
    (best first; unassessed places last). For maps and lists."""
    return recommendation.list_places(db, category)
