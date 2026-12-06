"""Tests for the curated dataset: file validity, pin/check logic, resolution
by id vs by search, and the resumable seeding loop (fakes for all network)."""

import json
from collections import Counter
from contextlib import contextmanager

import pytest

from app.agents.contracts import LocationResolutionOutput
from app.models import Location
from app.services import seeding
from app.services.errors import ServiceError
from app.services.seeding import SeedEntry, SeedError, SeedResult


# ── the real data file ───────────────────────────────────────────────────

def test_the_shipped_dataset_is_valid_and_balanced():
    entries = seeding.load_entries()
    assert len(entries) == 20
    assert Counter(e.category for e in entries) == {c: 4 for c in
        ("hospital", "mall", "restaurant", "college", "tourist_attraction")}
    assert len({e.key for e in entries}) == 20


# ── loading and pinning ──────────────────────────────────────────────────

def write(tmp_path, items):
    path = tmp_path / "places.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


def item(key="a_place", **kw):
    return {"key": key, "name": "A Place", "category": "mall", **kw}


def test_load_rejects_bad_entries(tmp_path):
    for bad, why in [
        (item(category="spaceport"), "category"),
        (item(key="Bad Key"), "key"),
        (item(osm_ref="123"), "osm_ref"),
    ]:
        with pytest.raises(ValueError, match=why):
            seeding.load_entries(write(tmp_path, [bad]))


def test_load_rejects_duplicates(tmp_path):
    with pytest.raises(ValueError, match="duplicate keys"):
        seeding.load_entries(write(tmp_path, [item("x"), item("x")]))
    with pytest.raises(ValueError, match="same osm_ref"):
        seeding.load_entries(write(tmp_path, [item("x", osm_ref="W1"), item("y", osm_ref="W1")]))


def test_save_pins_only_touches_osm_ref(tmp_path):
    path = write(tmp_path, [item("x", note="keep me"), item("y", osm_ref="W9")])
    seeding.save_pins({"x": "W123"}, path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved[0] == {"key": "x", "name": "A Place", "category": "mall", "note": "keep me", "osm_ref": "W123"}
    assert saved[1]["osm_ref"] == "W9"
    assert [e.osm_ref for e in seeding.load_entries(path)] == ["W123", "W9"]


# ── checks on a resolution ───────────────────────────────────────────────

RUBY = SeedEntry(key="ruby", name="Ruby Hall Clinic", category="hospital")


def row(osm_class="amenity", kind="clinic", name="Ruby Hall Clinic", **kw):
    """A Nominatim result. osm_class/kind are OSM's category/type tags (amenity=clinic)."""
    return {"osm_type": "way", "osm_id": 53098668, "category": osm_class, "type": kind,
            "lat": "18.5336", "lon": "73.8771", "display_name": f"{name}, Bund Garden Road, Pune", **kw}


def test_correct_resolution_has_no_problems():
    assert seeding.check_resolution(RUBY, row(), {}) == []


def test_transport_object_is_a_problem():
    problems = seeding.check_resolution(RUBY, row("railway", "station"), {})
    assert len(problems) == 1 and "transport" in problems[0]


def test_object_of_another_category_is_a_problem():
    problems = seeding.check_resolution(RUBY, row("shop", "mall"), {})
    assert len(problems) == 1 and "'mall'" in problems[0] and "'hospital'" in problems[0]


def test_unmapped_osm_type_is_not_a_problem():
    """A temple is amenity=place_of_worship: not in our table, but not wrong."""
    temple = SeedEntry(key="t", name="Dagdusheth Ganpati Temple", category="tourist_attraction")
    assert seeding.check_resolution(temple, row("amenity", "place_of_worship", "Dagdusheth Halwai Ganpati"), {}) == []


def test_name_with_no_overlap_is_a_problem_unless_an_alternative_name_matches():
    other = row(name="Phoenix Avenue of Stars", category="shop", type="mall")
    phoenix = SeedEntry(key="p", name="Phoenix Marketcity", category="mall")
    assert seeding.check_resolution(phoenix, other, {}) == []            # shares "phoenix"
    unrelated = row(name="Seasons Mall", category="shop", type="mall")
    problems = seeding.check_resolution(phoenix, unrelated, {})
    assert len(problems) == 1 and "shares no distinctive word" in problems[0]
    assert seeding.check_resolution(phoenix, unrelated, {"alt_name": "Phoenix Marketcity"}) == []


# ── resolving an entry ───────────────────────────────────────────────────

@pytest.fixture
def osm(monkeypatch):
    state = {"search": [row("railway", "station", osm_id=1, osm_type="node"), row(osm_id=53098668)],
             "lookups": [], "searches": [], "object": row(osm_id=53098668)}

    def search(query):
        state["searches"].append(query)
        return state["search"]

    def lookup(ref):
        state["lookups"].append(ref)
        return state["object"] and {**state["object"], "namedetails": {"name": "Ruby Hall Clinic"}}

    monkeypatch.setattr(seeding, "search_candidates", search)
    monkeypatch.setattr(seeding, "lookup_object", lookup)
    return state


def test_unpinned_entry_is_searched_and_the_station_is_skipped(osm):
    resolved = seeding.resolve_entry(RUBY)
    assert osm["searches"] == ["Ruby Hall Clinic Pune"]               # default query: "<name> Pune"
    assert resolved.location.osm_ref == "W53098668" and resolved.ok and not resolved.pinned
    assert resolved.osm_label == "amenity=clinic"


def test_resolved_location_carries_the_curated_name_and_category(osm):
    osm["search"] = [row(name="Some OSM Name For It", osm_id=53098668)]
    entry = SeedEntry(key="r", name="Ruby Hall Clinic", category="hospital", query="Ruby Hall Clinic Sassoon Road")
    resolved = seeding.resolve_entry(entry)
    assert osm["searches"] == ["Ruby Hall Clinic Sassoon Road"]
    assert resolved.location.name == "Ruby Hall Clinic" and resolved.location.category == "hospital"
    assert resolved.osm_name == "Some OSM Name For It"


def test_pinned_entry_is_looked_up_by_id_never_searched(osm):
    entry = RUBY.model_copy(update={"osm_ref": "W53098668"})
    resolved = seeding.resolve_entry(entry)
    assert osm["searches"] == [] and osm["lookups"] == ["W53098668"]
    assert resolved.pinned and resolved.ok and resolved.location.osm_ref == "W53098668"


def test_pinned_object_that_no_longer_exists_is_an_error(osm):
    osm["object"] = None
    with pytest.raises(SeedError, match="does not exist"):
        seeding.resolve_entry(RUBY.model_copy(update={"osm_ref": "W1"}))


def test_search_with_no_results_is_an_error(osm):
    osm["search"] = []
    with pytest.raises(SeedError, match="found nothing"):
        seeding.resolve_entry(RUBY)


def test_unpinned_entry_that_resolves_to_a_wrong_object_reports_problems(osm):
    osm["search"] = [row("railway", "station", osm_type="node", osm_id=7)]      # only the station exists
    resolved = seeding.resolve_entry(RUBY)
    assert not resolved.ok and "transport" in resolved.problems[0]


# ── the seeding loop (fakes) ─────────────────────────────────────────────

class FakeResponse:
    def __init__(self, complete=True, cached=False, warnings=()):
        self.complete, self.cached, self.warnings = complete, cached, list(warnings)
        self.scoring = type("S", (), {"overall_score": 61.5, "confidence_score": 40.0, "evidence_level": "moderate"})()


@contextmanager
def fake_session():
    yield object()


def fake_resolved(entry, problems=()):
    location = LocationResolutionOutput(location_id="loc_x", name=entry.name, category=entry.category,
                                        latitude=1.0, longitude=2.0, osm_ref=entry.osm_ref)
    return seeding.ResolvedEntry(entry, location, "amenity=clinic", entry.name, bool(entry.osm_ref), list(problems))


def pinned(key, ref):
    return SeedEntry(key=key, name=key.title(), category="hospital", osm_ref=ref)


def run_loop(entries, resolve=None, seed=None, **kw):
    lines = []
    results = seeding.seed_all(entries, fake_session, progress=lines.append,
                               resolve=resolve or (lambda e: fake_resolved(e)),
                               seed=seed or (lambda db, r, refresh: FakeResponse()), **kw)
    return results, lines


def test_loop_seeds_every_pinned_entry():
    results, lines = run_loop([pinned("a", "W1"), pinned("b", "W2")])
    assert [r.status for r in results] == ["done", "done"] and results[0].overall == 61.5
    assert "[1/2] a: DONE  score 61.5" in lines[0]


def test_unpinned_entries_are_skipped_unless_allowed():
    entry = SeedEntry(key="u", name="U", category="mall")
    assert run_loop([entry])[0][0].status == "unpinned"
    assert run_loop([entry], allow_unpinned=True)[0][0].status == "done"


def test_entries_with_problems_are_never_seeded():
    entry = SeedEntry(key="u", name="U", category="mall")
    called = []
    results, _ = run_loop([entry], resolve=lambda e: fake_resolved(e, ["wrong kind"]),
                          seed=lambda *a: called.append(1), allow_unpinned=True)
    assert results[0].status == "check" and "wrong kind" in results[0].detail and not called


def test_incomplete_assessments_are_reported_as_incomplete():
    results, lines = run_loop([pinned("a", "W1")],
                              seed=lambda db, r, refresh: FakeResponse(False, warnings=["web_text unavailable"]))
    assert results[0].status == "incomplete" and "web_text unavailable" in lines[0]


def test_one_failure_does_not_stop_the_others():
    def seed(db, resolved, refresh):
        if resolved.entry.key == "bad":
            raise ServiceError(502, "Web evidence retrieval failed: boom")
        if resolved.entry.key == "worse":
            raise RuntimeError("unexpected")
        return FakeResponse()

    results, _ = run_loop([pinned("a", "W1"), pinned("bad", "W2"), pinned("worse", "W3"), pinned("c", "W4")], seed=seed)
    assert [r.status for r in results] == ["done", "failed", "failed", "done"]
    assert "boom" in results[1].detail and "RuntimeError" in results[2].detail


def test_resolution_errors_are_reported_per_entry():
    def resolve(entry):
        raise SeedError("pinned object does not exist")

    results, _ = run_loop([pinned("a", "W1")], resolve=resolve)
    assert results[0].status == "failed" and "does not exist" in results[0].detail


def test_refresh_flag_reaches_the_seeder():
    seen = []
    run_loop([pinned("a", "W1")], seed=lambda db, r, refresh: seen.append(refresh) or FakeResponse(), refresh=True)
    assert seen == [True]


# ── storing for real (PostGIS) ───────────────────────────────────────────

def test_seed_entry_stores_renames_and_assesses_without_duplicating(db, monkeypatch):
    assessed = []
    monkeypatch.setattr(seeding.assessment_service, "assess_location",
                        lambda db_, location, refresh=False: assessed.append((location.name, location.category, refresh)) or "resp")
    entry = SeedEntry(key="t", name="TEST Seed Marketcity", category="mall", osm_ref="W900000001")
    resolved = fake_resolved(entry)

    assert seeding.seed_entry(db, resolved) == "resp"
    # the same place again (new random location_id each resolve, like the real thing)
    again = fake_resolved(entry)
    again.location = again.location.model_copy(update={"location_id": "loc_other"})
    seeding.seed_entry(db, again, refresh=True)
    assert db.query(Location).filter(Location.osm_ref == "W900000001").count() == 1
    assert assessed == [("TEST Seed Marketcity", "mall", False), ("TEST Seed Marketcity", "mall", True)]


def test_seed_entry_overrides_the_name_and_category_of_an_existing_row(db, monkeypatch):
    monkeypatch.setattr(seeding.assessment_service, "assess_location", lambda *a, **k: "resp")
    db.add(Location(id="loc_oldrow", osm_ref="W900000002", name="TEST Phoenix Avenue of Stars",
                    category="unknown", latitude=18.56, longitude=73.91))
    db.flush()
    entry = SeedEntry(key="t", name="TEST Phoenix Marketcity", category="mall", osm_ref="W900000002")
    seeding.seed_entry(db, fake_resolved(entry))
    row = db.get(Location, "loc_oldrow")
    assert (row.name, row.category) == ("TEST Phoenix Marketcity", "mall")


def test_report_rows_reflect_stored_assessments(db):
    entry = SeedEntry(key="t", name="TEST Reported", category="mall", osm_ref="W900000003")
    assert seeding.report_rows(db, [entry]) == [
        {"key": "t", "name": "TEST Reported", "category": "mall", "stored": False}]
