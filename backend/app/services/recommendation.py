"""
Inclusive place recommendation: "this place scores poorly — what nearby
place of the same kind is more accessible?"

Rules (kept simple so every suggestion can be explained):
  * Same category, within `radius_km` of the target (PostGIS ST_DWithin on
    the geography column, so distances are real metres).
  * Only places with a stored assessment whose evidence level is better
    than "insufficient": a neutral 50 built on no evidence is not a
    recommendation.
  * By default only places that score HIGHER than the target (when the
    target has been assessed).
  * Ranked by overall score, then confidence, then distance.
  * The assessment used for each place is its latest COMPLETE one, falling
    back to the latest incomplete one (same preference as the cache).

Discovery (Step 5): discover_alternatives() first asks the Place Discovery
agent for every same-category place OpenStreetMap knows around the target,
stores them, ASSESSES a few that have no assessment yet (most promising
first), then recommends as above. So any place a user searches for gets
real alternatives, not only the seeded ones.
"""

import uuid
from functools import lru_cache

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agents import place_discovery
from app.agents.contracts import LocationResolutionOutput
from app.features import DEFAULT_PROFILE, FEATURES, PROFILES, SCORING_CATEGORIES
from app.models import Assessment, Location
from app.schemas import Alternative, AlternativesResponse, DiscoveryResponse, PlaceSummary
from app.services.errors import ServiceError
from app.services.location_store import get_location, store_resolved

DEFAULT_RADIUS_KM = 10.0
MAX_RADIUS_KM = 50.0
CATEGORY_GAP = 10.0        # points a category must be better by to be mentioned as a reason
MIN_GAIN = 3.0             # an alternative must score at least this much higher to count as "more accessible"
MAX_REASONS = 4


def latest_assessments(db: Session, location_ids: list[str] | None = None) -> dict[str, Assessment]:
    """location_id -> the assessment to show for it (latest complete, else latest)."""
    q = db.query(Assessment)
    if location_ids is not None:
        if not location_ids:
            return {}
        q = q.filter(Assessment.location_id.in_(location_ids))
    rows = (q.distinct(Assessment.location_id)
             .order_by(Assessment.location_id, Assessment.complete.desc(),
                       Assessment.created_at.desc(), Assessment.id.desc())
             .all())
    return {r.location_id: r for r in rows}


def summarize(location: Location, assessment: Assessment | None) -> PlaceSummary:
    base = dict(location_id=location.id, name=location.name, category=location.category,
                latitude=location.latitude, longitude=location.longitude, address=location.address)
    if assessment is None:
        return PlaceSummary(**base)
    scoring = (assessment.report or {}).get("scoring", {})
    return PlaceSummary(
        **base,
        assessment_id=assessment.id,
        overall_score=assessment.overall_score,
        confidence_score=assessment.confidence_score,
        evidence_level=scoring.get("evidence_level"),
        complete=assessment.complete,
        assessed_at=assessment.created_at,
        verified_features=scoring.get("verified_features", []),
        barrier_features=scoring.get("barrier_features", []),
        category_scores=scoring.get("category_scores", []),
    )


def list_places(db: Session, category: str | None = None, profile: str | None = None) -> list[PlaceSummary]:
    q = db.query(Location)
    if category:
        q = q.filter(Location.category == category)
    locations = q.all()
    latest = latest_assessments(db, [l.id for l in locations])
    places = [summarize(l, latest.get(l.id)) for l in locations]
    places.sort(key=lambda p: (p.overall_score is None, -(p.score_for(profile) or 0), p.name.lower()))
    return places


def reasons_for(alt: PlaceSummary, target: PlaceSummary, distance_km: float, profile: str | None = None) -> list[str]:
    reasons: list[str] = []
    a, t = alt.score_for(profile), target.score_for(profile)
    if a is not None and t is not None:
        who = f" for the {PROFILES[profile].label.lower()} profile" if profile and profile != DEFAULT_PROFILE else ""
        gain = round(a - t)
        reasons.append(f"scores {gain:+d} point{'' if abs(gain) == 1 else 's'} higher{who} ({a:.0f} vs {t:.0f})")
    new_features = [f for f in alt.verified_features if f not in target.verified_features and f in FEATURES]
    if new_features:
        names = [FEATURES[f].label.lower() for f in new_features]
        more = f" and {len(names) - 3} more" if len(names) > 3 else ""
        reasons.append("verified: " + ", ".join(names[:3]) + more)
    target_scores = {c.category: c for c in target.category_scores}
    for c in alt.category_scores:
        t = target_scores.get(c.category)
        if c.assessed and t is not None and c.score - t.score >= CATEGORY_GAP:
            label = SCORING_CATEGORIES[c.category].label if c.category in SCORING_CATEGORIES else c.category
            reasons.append(f"better {label.lower()} ({c.score:.0f} vs {t.score:.0f})")
    reasons = reasons[:MAX_REASONS - 1]
    reasons.append(f"{distance_km:.1f} km away, {alt.evidence_level} evidence")
    return reasons


def find_alternatives(db: Session, location_id: str, radius_km: float = DEFAULT_RADIUS_KM,
                      limit: int = 3, better_only: bool = True, target: PlaceSummary | None = None,
                      profile: str | None = None) -> AlternativesResponse:
    """target: the place's numbers to compare against; default = its latest
    stored assessment (the orchestrator passes the one it is making now).
    profile: compare and rank by that mobility profile's score (default:
    the wheelchair score, i.e. overall_score)."""
    if profile is not None and profile not in PROFILES:
        raise ServiceError(422, f"Unknown profile {profile!r}; choose from: {', '.join(PROFILES)}")
    target_location = get_location(db, location_id)
    radius_km = min(max(radius_km, 0.1), MAX_RADIUS_KM)
    if target is None:
        target = summarize(target_location, latest_assessments(db, [location_id]).get(location_id))

    target_geom = select(Location.geom).where(Location.id == location_id).scalar_subquery()
    distance = func.ST_Distance(Location.geom, target_geom)
    rows = (db.query(Location, distance.label("metres"))
              .filter(Location.category == target_location.category,
                      Location.id != location_id,
                      func.ST_DWithin(Location.geom, target_geom, radius_km * 1000))
              .all())
    grounds = describe(target_location.osm_ref).bbox
    if grounds:                                      # a department inside a campus is the campus itself
        south, north, west, east = grounds
        rows = [(loc, m) for loc, m in rows
                if not (south <= loc.latitude <= north and west <= loc.longitude <= east)]
    latest = latest_assessments(db, [loc.id for loc, _ in rows])

    candidates: list[Alternative] = []
    for loc, metres in rows:
        summary = summarize(loc, latest.get(loc.id))
        if summary.overall_score is None or summary.evidence_level in (None, "insufficient"):
            continue
        mine, theirs = summary.score_for(profile), target.score_for(profile)
        diff = round(mine - theirs, 1) if theirs is not None else None
        if better_only and diff is not None and diff < MIN_GAIN:
            continue
        km = round(metres / 1000, 2)
        candidates.append(Alternative(**summary.model_dump(), distance_km=km, score_difference=diff,
                                      reasons=reasons_for(summary, target, km, profile)))

    candidates.sort(key=lambda a: (-a.score_for(profile), -(a.confidence_score or 0), a.distance_km))
    alternatives = candidates[:max(limit, 0)]

    note = None
    if not alternatives:
        what = "more accessible " if better_only and target.overall_score is not None else ""
        note = (f"No assessed {what}{target_location.category} with enough evidence within {radius_km:g} km. "
                f"Try a larger radius or assess more places nearby.")
    return AlternativesResponse(target=target, radius_km=radius_km, alternatives=alternatives, note=note)


DISCOVERY_MAX_RADIUS_KM = 10.0
DISCOVERY_STORE_LIMIT = 25      # candidates stored per discovery (cheap)
DISCOVERY_ASSESS_LIMIT = 3      # full assessments per discovery (about a minute each)


def _assess(db: Session, location: Location):
    """Assess a discovered place. recommend=False: it must not start its own
    search for alternatives (that would recurse through the neighbourhood)."""
    from app.services.assessment import assess_location     # late import: assessment imports this module lazily
    return assess_location(db, location, recommend=False)


@lru_cache(maxsize=256)
def _describe_cached(osm_ref: str):
    return place_discovery.describe_target(osm_ref)


def describe(osm_ref: str | None):
    """The target's OSM kind and grounds (one Nominatim lookup per place, then cached)."""
    return _describe_cached(osm_ref) if osm_ref else place_discovery.TargetInfo(None, None)


def discover_alternatives(db: Session, location_id: str, radius_km: float = 3.0, assess: int = DISCOVERY_ASSESS_LIMIT,
                          nearby=None, assess_one=None, target: PlaceSummary | None = None) -> DiscoveryResponse:
    nearby = nearby or place_discovery.nearby_places
    assess_one = assess_one or _assess
    place = get_location(db, location_id)
    radius_km = min(max(radius_km, 0.2), DISCOVERY_MAX_RADIUS_KM)
    try:
        found = nearby(place.category, place.latitude, place.longitude, int(radius_km * 1000))
    except place_discovery.DiscoveryError as e:
        raise ServiceError(502, str(e))
    found = [p for p in found if p.osm_ref != place.osm_ref and p.name.casefold() != place.name.casefold()]
    found = place_discovery.rank_for_target(found, describe(place.osm_ref))

    stored_new, candidates = 0, []
    for p in found[:DISCOVERY_STORE_LIMIT]:
        resolved, created = store_resolved(db, LocationResolutionOutput(
            location_id=f"loc_{uuid.uuid4().hex[:12]}", name=p.name, category=p.category,
            latitude=p.latitude, longitude=p.longitude, address=p.address, osm_ref=p.osm_ref))
        stored_new += created
        if resolved.location_id != location_id:
            candidates.append(resolved.location_id)

    already = latest_assessments(db, candidates)
    assessed, failed, assessed_ids = [], [], []
    for cid in candidates:
        if len(assessed) + len(failed) >= max(assess, 0):
            break
        if cid in already:
            continue
        location = db.get(Location, cid)
        try:
            assess_one(db, location)
            assessed.append(location.name)
            assessed_ids.append(cid)
        except ServiceError as e:
            failed.append(f"{location.name}: {e.detail}")
        except Exception as e:                       # one place failing never stops the others
            failed.append(f"{location.name}: {type(e).__name__}: {e}")

    latest = latest_assessments(db, assessed_ids)
    assessed_places = [summarize(db.get(Location, i), latest.get(i)) for i in assessed_ids]
    return DiscoveryResponse(radius_km=radius_km, found=len(found), source=found[0].source if found else "",
                             stored_new=stored_new, assessed=assessed, assessed_places=assessed_places,
                             failed=failed,
                             alternatives=find_alternatives(db, location_id, radius_km, limit=5, target=target))
