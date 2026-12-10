"""
User verification and feedback: visitors confirm or dispute features.

Every report is stored. For scoring, the reports about one feature become
"user" observations, one per verdict (present / absent): confidence grows
with the number of agreeing reports (one report 0.6, five or more 0.95), so
a single prank cannot outweigh a curated map tag, and opposite reports are
both kept, exactly like contradicting web sources.

After a report the place is RE-SCORED at once from its last assessment's
observations plus all reports (no new web search, no models re-run).
"""

from collections import defaultdict

from sqlalchemy.orm import Session

from app.agents.contracts import Observation
from app.features import DETECTED, FEATURES, NOT_DETECTED
from app.models import Feedback
from app.services.errors import ServiceError
from app.services.location_store import get_location

VERDICTS = {"present": DETECTED, "absent": NOT_DETECTED}
MAX_COMMENT = 300


def add_feedback(db: Session, location_id: str, feature: str, verdict: str, comment: str | None = None) -> Feedback:
    get_location(db, location_id)
    if feature not in FEATURES:
        raise ServiceError(422, f"unknown feature {feature!r}")
    if verdict not in VERDICTS:
        raise ServiceError(422, "verdict must be 'present' or 'absent'")
    row = Feedback(location_id=location_id, feature=feature, verdict=verdict,
                   comment=(" ".join((comment or "").split())[:MAX_COMMENT] or None))
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def list_feedback(db: Session, location_id: str) -> list[Feedback]:
    return (db.query(Feedback).filter(Feedback.location_id == location_id)
            .order_by(Feedback.created_at.desc(), Feedback.id.desc()).all())


def confidence_for(count: int) -> float:
    return round(min(0.95, 0.5 + 0.1 * count), 2)


def feedback_observations(rows: list[Feedback]) -> list[Observation]:
    groups: dict[tuple[str, str], list[Feedback]] = defaultdict(list)
    for r in rows:
        if r.feature in FEATURES and r.verdict in VERDICTS:
            groups[(r.feature, r.verdict)].append(r)
    out = []
    for (feature, verdict), items in sorted(groups.items()):
        items.sort(key=lambda r: (r.created_at is None, r.created_at), reverse=True)
        latest = next((r.comment for r in items if r.comment), None)
        n = len(items)
        evidence = f"{n} visitor report{'s' if n > 1 else ''}: {'has it' if verdict == 'present' else 'does not have it'}"
        if latest:
            evidence += f' — "{latest}"'
        out.append(Observation(feature=feature, status=VERDICTS[verdict], confidence=confidence_for(n),
                               source="user", evidence=evidence))
    return out
