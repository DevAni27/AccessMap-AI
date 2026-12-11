"""Collecting and reading stored web evidence."""

from sqlalchemy.orm import Session

from app.agents.contracts import EvidenceSentence, OSMTag, WebEvidenceInput, WebEvidenceOutput
from app.agents.web_evidence import fetch_web_evidence
from app.models import Evidence, Location
from app.services.errors import ServiceError


def latest_evidence(db: Session, location_id: str) -> Evidence | None:
    return (
        db.query(Evidence)
        .filter(Evidence.location_id == location_id)
        .order_by(Evidence.created_at.desc(), Evidence.id.desc())
        .first()
    )


def is_reusable(row: Evidence) -> bool:
    """Stored evidence is worth reusing only if every source worked. Rows from
    before source statuses existed (NULL) are of unknown quality, and rows
    from before full-text reading (sentences NULL) lack most of the text:
    redo them."""
    status = row.source_status
    return (status is not None and row.sentences is not None
            and not any(v.startswith("unavailable") for v in status.values()))


def collect_evidence(db: Session, location: Location, progress=None) -> Evidence:
    """Run the Web Evidence agent for a location and store the result as a
    new Evidence row (earlier runs are kept)."""
    agent_input = WebEvidenceInput(
        location_id=location.id,
        location_name=location.name,
        latitude=location.latitude,
        longitude=location.longitude,
        osm_ref=location.osm_ref,
    )
    try:
        result = fetch_web_evidence(agent_input, progress=progress) if progress else fetch_web_evidence(agent_input)
    except Exception as e:
        raise ServiceError(502, f"Web evidence retrieval failed: {e}")

    earlier = (db.query(Evidence).filter(Evidence.location_id == location.id)
               .order_by(Evidence.created_at.desc(), Evidence.id.desc()).all())
    snippets, sentences, images, status = merge_runs(
        result.text_snippets, [s.model_dump() for s in result.sentences], result.image_urls,
        dict(result.source_status), earlier)
    row = Evidence(
        location_id=location.id,
        osm_tags=[tag.model_dump() for tag in result.osm_tags],
        image_urls=images,
        text_snippets=snippets,
        source_status=status,
        sentences=sentences,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def merge_runs(snippets: list[str], sentences: list[dict], images: list[str], status: dict[str, str],
               earlier: list[Evidence]) -> tuple[list[str], list[dict], list[str], dict[str, str]]:
    """Evidence accumulates: a page found in an earlier run is still evidence
    even if today's search no longer returns it. New items come first; earlier
    ones are added once each (snippets by text, sentences by text + page,
    photos by URL). Map tags are not merged: the current map is the truth."""
    snippets, sentences, images = list(snippets), list(sentences), list(images)
    seen_snip, seen_sent, seen_img = set(snippets), {(x.get("text"), x.get("url")) for x in sentences}, set(images)
    kept = {"snippets": 0, "sentences": 0, "photos": 0}
    for row in earlier:
        for t in row.text_snippets or []:
            if t not in seen_snip:
                seen_snip.add(t); snippets.append(t); kept["snippets"] += 1
        for x in row.sentences or []:
            key = (x.get("text"), x.get("url"))
            if key not in seen_sent:
                seen_sent.add(key); sentences.append(x); kept["sentences"] += 1
        for u in row.image_urls or []:
            if u not in seen_img:
                seen_img.add(u); images.append(u); kept["photos"] += 1
    if any(kept.values()):
        status["earlier_runs"] = (f"ok: kept {kept['sentences']} sentences, {kept['snippets']} snippets and "
                                  f"{kept['photos']} photos found by {len(earlier)} earlier run(s)")
    return snippets, sentences, images, status


def to_web_evidence(row: Evidence) -> WebEvidenceOutput:
    return WebEvidenceOutput(
        location_id=row.location_id,
        osm_tags=[OSMTag.model_validate(t) for t in (row.osm_tags or [])],
        image_urls=row.image_urls or [],
        text_snippets=row.text_snippets or [],
        sentences=stored_sentences(row),
        source_status=row.source_status or {},
    )


def stored_sentences(row: Evidence) -> list[EvidenceSentence]:
    return [EvidenceSentence.model_validate(s) for s in (row.sentences or [])]
