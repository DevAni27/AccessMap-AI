"""
The curated demo dataset: loading it, resolving each entry to exactly one
OpenStreetMap object, and storing + assessing it.

Why this is stricter than the interactive search: the 20 demo places are the
whole demo, so each one is PINNED to an OSM id (`osm_ref` in
data/pune_locations.json). The first time, `scripts/preflight.py` resolves
each query, checks the result (is it the right kind of object? does its name
match?), prints it for you to review, and pins the ones that pass. From then
on the seed script looks places up by id, so a search that ranks differently
tomorrow can never swap one place for another.
"""

import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, field_validator

from app.agents.contracts import LocationResolutionOutput
from app.agents.location_resolution import (
    CATEGORY_MAP,
    NON_PLACE_CLASSES,
    VALID_CATEGORIES,
    _build_osm_ref,
    choose_candidate,
    search_candidates,
)
from app.agents.web_evidence import GENERIC_NAME_WORDS, lookup_object
from app.services import assessment as assessment_service
from app.services.errors import ServiceError
from app.services.location_store import get_location, store_resolved

DEFAULT_FILE = Path(__file__).resolve().parents[2] / "data" / "pune_locations.json"


class SeedError(Exception):
    """One entry could not be resolved; the message says why."""


class SeedEntry(BaseModel):
    key: str                        # short unique id, e.g. "ruby_hall"
    name: str                       # the name shown to users and used for the web search
    category: str                   # one of the five categories; set by us, never guessed
    query: str | None = None        # what to search on OSM (default: "<name> Pune")
    osm_ref: str | None = None      # the pinned OSM object, e.g. "W53098668"
    note: str | None = None

    @field_validator("key")
    @classmethod
    def _key_is_slug(cls, value):
        if not re.fullmatch(r"[a-z0-9_]+", value):
            raise ValueError(f"key {value!r} must be lowercase letters, digits and underscores")
        return value

    @field_validator("category")
    @classmethod
    def _known_category(cls, value):
        if value not in VALID_CATEGORIES:
            raise ValueError(f"category {value!r} is not one of {sorted(VALID_CATEGORIES)}")
        return value

    @field_validator("osm_ref")
    @classmethod
    def _osm_ref_format(cls, value):
        if value is not None and not re.fullmatch(r"[NWR]\d+", value):
            raise ValueError(f"osm_ref {value!r} must look like W123456, N42 or R7")
        return value


def load_entries(path: Path = DEFAULT_FILE) -> list[SeedEntry]:
    entries = [SeedEntry(**item) for item in json.loads(Path(path).read_text(encoding="utf-8"))]
    keys = [e.key for e in entries]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate keys in {path}: {sorted({k for k in keys if keys.count(k) > 1})}")
    refs = [e.osm_ref for e in entries if e.osm_ref]
    if len(set(refs)) != len(refs):
        raise ValueError(f"the same osm_ref is pinned for two entries in {path}")
    return entries


def save_pins(pins: dict[str, str], path: Path = DEFAULT_FILE) -> None:
    """Write osm_ref values into the JSON file, leaving everything else as it was."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    for item in raw:
        if item["key"] in pins:
            item["osm_ref"] = pins[item["key"]]
    path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ── resolving one entry ──────────────────────────────────────────────────

def _distinctive(name: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", name.lower()) if len(w) > 3 and w not in GENERIC_NAME_WORDS]


def check_resolution(entry: SeedEntry, row: dict, namedetails: dict | None) -> list[str]:
    """Reasons to doubt that `row` (a Nominatim result) is the place `entry`
    means. Empty list = looks right."""
    problems = []
    osm_class, osm_type = row.get("category"), row.get("type")
    mapped = CATEGORY_MAP.get((osm_class, osm_type))
    if osm_class in NON_PLACE_CLASSES:
        problems.append(f"resolved object is {osm_class}={osm_type} (transport or infrastructure), not a place")
    elif mapped and mapped != entry.category:
        problems.append(f"OSM type {osm_class}={osm_type} means '{mapped}', but the entry is a '{entry.category}'")

    names = [row.get("display_name", "").split(",")[0]]
    for value in (namedetails or {}).values():
        names.extend(str(value).split(";"))
    tokens = _distinctive(entry.name)
    if tokens and not any(t in " ".join(names).lower() for t in tokens):
        problems.append(f"resolved name {names[0]!r} shares no distinctive word with {entry.name!r}")
    return problems


@dataclass
class ResolvedEntry:
    entry: SeedEntry
    location: LocationResolutionOutput
    osm_label: str                  # e.g. "amenity=clinic"
    osm_name: str                   # OSM's own name for the object
    pinned: bool
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def resolve_entry(entry: SeedEntry) -> ResolvedEntry:
    """Find the entry's OSM object: by its pinned id if it has one, otherwise
    by search (then checked). The stored name and category are the curated ones."""
    if entry.osm_ref:
        row = lookup_object(entry.osm_ref)
        if row is None:
            raise SeedError(f"pinned object {entry.osm_ref} does not exist on Nominatim any more")
        problems: list[str] = []
    else:
        results = search_candidates(entry.query or f"{entry.name} Pune")
        if not results:
            raise SeedError(f"Nominatim found nothing in Pune for {entry.query or entry.name!r}")
        row = choose_candidate(results)
        try:
            details = lookup_object(_build_osm_ref(row) or "")
        except Exception:
            details = None
        problems = check_resolution(entry, row, (details or {}).get("namedetails"))

    location = LocationResolutionOutput(
        location_id=f"loc_{uuid.uuid4().hex[:12]}",
        name=entry.name,
        category=entry.category,
        latitude=float(row["lat"]),
        longitude=float(row["lon"]),
        address=row.get("display_name"),
        osm_ref=_build_osm_ref(row),
    )
    return ResolvedEntry(
        entry=entry, location=location,
        osm_label=f"{row.get('category')}={row.get('type')}",
        osm_name=row.get("display_name", "").split(",")[0],
        pinned=bool(entry.osm_ref), problems=problems,
    )


# ── storing and assessing ────────────────────────────────────────────────

def seed_entry(db, resolved: ResolvedEntry, refresh: bool = False):
    """Store the place (or find it, if it is stored already), make it carry the
    curated name and category, and assess it. Returns the AssessmentResponse."""
    stored, _created = store_resolved(db, resolved.location)
    location = get_location(db, stored.location_id)
    if (location.name, location.category) != (resolved.entry.name, resolved.entry.category):
        location.name, location.category = resolved.entry.name, resolved.entry.category
        db.commit()
    return assessment_service.assess_location(db, location, refresh=refresh)


@dataclass
class SeedResult:
    key: str
    status: str            # done | incomplete | failed | unpinned | check
    detail: str = ""
    overall: float | None = None
    confidence: float | None = None
    level: str | None = None


def seed_all(
    entries: list[SeedEntry],
    session_factory: Callable,
    *,
    refresh: bool = False,
    allow_unpinned: bool = False,
    progress: Callable[[str], None] = print,
    resolve: Callable = resolve_entry,
    seed: Callable = seed_entry,
) -> list[SeedResult]:
    """Seed every entry. One entry failing never stops the rest, and running
    it again only redoes what is missing: complete assessments come from cache."""
    results: list[SeedResult] = []
    for i, entry in enumerate(entries, 1):
        tag = f"[{i}/{len(entries)}] {entry.key}"
        if not entry.osm_ref and not allow_unpinned:
            results.append(SeedResult(entry.key, "unpinned", "no osm_ref: run scripts/preflight.py --pin first"))
            progress(f"{tag}: SKIPPED, not pinned yet")
            continue
        try:
            resolved = resolve(entry)
            if resolved.problems:
                results.append(SeedResult(entry.key, "check", "; ".join(resolved.problems)))
                progress(f"{tag}: SKIPPED, needs a look: {'; '.join(resolved.problems)}")
                continue
            with session_factory() as db:
                response = seed(db, resolved, refresh)
        except (SeedError, ServiceError) as e:
            results.append(SeedResult(entry.key, "failed", getattr(e, "detail", None) or str(e)))
            progress(f"{tag}: FAILED, {results[-1].detail}")
            continue
        except Exception as e:  # keep going: one bad place must not stop the run
            results.append(SeedResult(entry.key, "failed", f"{type(e).__name__}: {e}"))
            progress(f"{tag}: FAILED, {results[-1].detail}")
            continue

        s = response.scoring
        status = "done" if response.complete else "incomplete"
        results.append(SeedResult(entry.key, status, "; ".join(response.warnings), s.overall_score,
                                  s.confidence_score, s.evidence_level))
        progress(f"{tag}: {status.upper()}  score {s.overall_score:.1f}  confidence {s.confidence_score:.1f} "
                 f"({s.evidence_level}){'  cached' if response.cached else ''}"
                 + (f"  WARNINGS: {'; '.join(response.warnings)}" if response.warnings else ""))
    return results


def report_rows(db, entries: list[SeedEntry]) -> list[dict]:
    """One summary row per entry from what is stored (no network)."""
    from app.models import Location
    rows = []
    for entry in entries:
        row = {"key": entry.key, "name": entry.name, "category": entry.category, "stored": False}
        location = db.query(Location).filter(Location.osm_ref == entry.osm_ref).first() if entry.osm_ref else None
        latest = assessment_service.latest_assessment(db, location.id) if location else None
        if latest is not None:
            report = latest.report
            row.update(
                stored=True, overall=latest.overall_score, confidence=latest.confidence_score,
                level=report["scoring"]["evidence_level"], complete=latest.complete,
                observations=len(report["observations"]),
                sources=report["evidence"].get("sources", {}),
                warnings=report.get("warnings", []),
            )
        rows.append(row)
    return rows
