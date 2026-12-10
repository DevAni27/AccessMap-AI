"""Place Discovery agent (OpenStreetMap / Overpass faked) and the discover-and-
recommend service (real PostGIS, rolled back)."""

import pytest
import requests

from app.agents import place_discovery as pd
from app.services import recommendation as rec
from tests.test_recommendation import BASE, CAT, assess, km_north, place


def test_category_tags_come_from_the_resolution_table_not_a_list_of_places():
    assert ("amenity", "hospital") in pd.tag_filters("hospital") and ("shop", "mall") in pd.tag_filters("mall")
    q = pd.build_query("hospital", 18.52, 73.85, 3000)
    assert 'nwr["amenity"~"^(clinic|doctors|hospital)$"]["name"](around:3000,18.520000,73.850000);' in q
    assert q.startswith("[out:json]")
    with pytest.raises(pd.DiscoveryError):
        pd.build_query("spaceport", 18.5, 73.8, 1000)


def element(id_, name, kind="way", lat=18.53, lon=73.86, **tags):
    el = {"type": kind, "id": id_, "tags": {"name": name, **tags}}
    if kind == "node":
        el.update(lat=lat, lon=lon)
    else:
        el["center"] = {"lat": lat, "lon": lon}
    return el


def test_elements_become_places_with_refs_centres_and_distance():
    data = {"elements": [element(1, "Near Hospital", lat=18.5205, lon=73.8567), element(2, "No Coords", lat=None),
                         {"type": "node", "id": 3, "lat": 18.5, "lon": 73.8, "tags": {}},     # unnamed
                         element(4, "Point Clinic", kind="node", lat=18.53, lon=73.86)]}
    data["elements"][1].pop("center")
    places = pd.parse_elements(data, "hospital", *BASE)
    assert {p.osm_ref for p in places} == {"W1", "N4"}
    near = next(p for p in places if p.osm_ref == "W1")
    assert near.distance_m < 50 and near.category == "hospital"


def test_places_with_access_tags_then_websites_then_nearest_come_first():
    data = {"elements": [element(1, "Plain Near", lat=18.5206),
                         element(2, "Has Website Far", lat=18.56, website="https://x.example"),
                         element(3, "Wheelchair Far", lat=18.58, wheelchair="yes")]}
    assert [p.name for p in pd.parse_elements(data, "hospital", *BASE)] == ["Wheelchair Far", "Has Website Far", "Plain Near"]


def test_one_place_drawn_twice_is_kept_once():
    data = {"elements": [element(1, "Ruby Hall Clinic"), element(2, "Ruby Hall Clinic", kind="node", wheelchair="yes")]}
    (p,) = pd.parse_elements(data, "hospital", *BASE)
    assert p.osm_ref == "N2"                       # the one that says something about access


def nominatim_hit(osm_id, name, cat="amenity", typ="hospital", lat=18.5210, lon=73.8567, **extra):
    return {"osm_type": "way", "osm_id": osm_id, "category": cat, "type": typ, "lat": str(lat), "lon": str(lon),
            "name": name, "namedetails": {"name": name}, "extratags": extra}


def no_search(params):
    raise AssertionError("Nominatim must not be asked when Overpass answers")


def test_busy_servers_are_skipped_until_one_answers():
    calls = []

    def post(url, query):
        calls.append(url)
        if len(calls) < 3:
            raise pd.ServerAnswer("HTTP 429") if len(calls) == 1 else requests.ReadTimeout("slow")
        return {"elements": [element(9, "Mirror Mall")]}

    assert [p.name for p in pd.nearby_places("mall", *BASE, 2000, post=post, search=no_search)] == ["Mirror Mall"]
    assert calls == pd.OVERPASS_URLS


def busy(url, query):
    raise pd.ServerAnswer("HTTP 504")


def test_without_overpass_nominatim_finds_places_with_the_categorys_tags_only():
    asked = []

    def search(params):
        asked.append(params["q"])
        return {"hospital": [nominatim_hit(1, "City Hospital", wheelchair="yes"),
                             nominatim_hit(2, "Hospital Road", cat="highway", typ="residential"),
                             nominatim_hit(3, "Far Hospital", lat=18.70)]}.get(params["q"], [])

    places = pd.nearby_places("hospital", *BASE, 2000, post=busy, search=search)
    assert asked == ["clinic", "doctors", "hospital"]                    # every tag word of the category
    assert [(p.name, p.osm_ref, p.source) for p in places] == [("City Hospital", "W1", "nominatim")]
    assert places[0].tags["wheelchair"] == "yes"


def test_the_search_box_surrounds_the_place():
    left, top, right, bottom = map(float, pd.viewbox(18.52, 73.85, 1113).split(","))
    assert bottom < 18.52 < top and left < 73.85 < right and round(top - 18.52, 3) == 0.010


def test_when_nothing_answers_every_reason_is_reported():
    def search(params):
        raise pd.ServerAnswer("HTTP 503")
    with pytest.raises(pd.DiscoveryError) as e:
        pd.nearby_places("mall", *BASE, 2000, post=busy, search=search)
    assert "overpass-api.de: HTTP 504" in str(e.value) and "nominatim: HTTP 503" in str(e.value)


# ── discover + recommend (database) ───────────────────────────────────────

def found(name, km, ref, category=CAT, **tags):
    lat, lon = km_north(km)
    return pd.DiscoveredPlace(osm_ref=ref, name=name, category=category, latitude=lat, longitude=lon,
                              distance_m=km * 1000, tags=tags)


def test_discovered_places_are_stored_assessed_and_recommended(db):
    target = place(db, "Target")
    target.osm_ref = "TEST-DISC-T"
    assess(db, target, 40)
    already = place(db, "Already Scored", km=1)
    already.osm_ref = "TEST-DISC-A"
    assess(db, already, 60)
    db.flush()
    nearby = [found("Target", 0, "TEST-DISC-T"), found("Already Scored", 1, "TEST-DISC-A"),
              found("New Good", 2, "TEST-DISC-1"), found("New Bad", 3, "TEST-DISC-2"), found("Third", 4, "TEST-DISC-3")]
    scores = {"New Good": 80, "New Bad": 20}
    calls = []

    def assess_one(db_, loc):
        calls.append(loc.name)
        if loc.name == "Third":
            raise RuntimeError("search failed")
        assess(db_, loc, scores[loc.name])

    out = rec.discover_alternatives(db, target.id, radius_km=5, assess=3,
                                    nearby=lambda *a: nearby, assess_one=assess_one)
    assert out.found == 4 and out.stored_new == 3                       # the target itself is not "found"
    assert calls == ["New Good", "New Bad", "Third"]                     # the already scored place is not redone
    assert out.assessed == ["New Good", "New Bad"] and out.failed == ["Third: RuntimeError: search failed"]
    assert [a.name for a in out.alternatives.alternatives] == ["New Good", "Already Scored"]
    assert [(p.name, p.overall_score) for p in out.assessed_places] == [("New Good", 80), ("New Bad", 20)]


def test_the_assessment_budget_is_respected_and_reruns_reuse_stored_places(db):
    target = place(db, "Target2")
    nearby = [found(f"P{i}", i + 1, f"TEST-DISC-B{i}") for i in range(5)]
    calls = []
    run = lambda: rec.discover_alternatives(db, target.id, assess=2, nearby=lambda *a: nearby,
                                            assess_one=lambda d, loc: calls.append(loc.name) or assess(d, loc, 50))
    first = run()
    assert first.stored_new == 5 and calls == ["P0", "P1"]
    second = run()
    assert second.stored_new == 0 and calls == ["P0", "P1", "P2", "P3"]   # next ones, not the same again


def test_discovery_errors_are_502(client, db):
    target = place(db, "Target3")
    import app.agents.place_discovery as mod
    original = mod.nearby_places
    try:
        mod.nearby_places = lambda *a, **k: (_ for _ in ()).throw(pd.DiscoveryError("Overpass down"))
        r = client.post(f"/locations/{target.id}/discover", params={"assess": 0})
    finally:
        mod.nearby_places = original
    assert r.status_code == 502 and "Overpass down" in r.json()["detail"]


def test_discover_endpoint_validates_parameters(client, db):
    target = place(db, "Target4")
    assert client.post(f"/locations/{target.id}/discover", params={"assess": 9}).status_code == 422
    assert client.post("/locations/loc_nope/discover").status_code in (404, 502)


def test_places_inside_the_targets_grounds_are_not_alternatives_and_the_same_kind_comes_first():
    target = pd.TargetInfo(kind=("historic", "castle"), bbox=(18.518, 18.522, 73.854, 73.858))
    places = [pd.DiscoveredPlace("N1", "Department Inside", "tourist_attraction", 18.520, 73.856, 50, {"tourism": "museum"}),
              pd.DiscoveredPlace("N2", "Escape Room", "tourist_attraction", 18.53, 73.86, 900, {"tourism": "attraction", "website": "x"}),
              pd.DiscoveredPlace("N3", "Old Fort", "tourist_attraction", 18.54, 73.87, 2500, {"historic": "fort"}),
              pd.DiscoveredPlace("N4", "Old Castle", "tourist_attraction", 18.55, 73.88, 2900, {"historic": "castle"})]
    ranked = pd.rank_for_target(places, target)
    assert [p.name for p in ranked] == ["Old Fort", "Old Castle", "Escape Room"]     # historic first, inside dropped
    assert places[2].kind == ("historic", "fort")
    assert len(pd.rank_for_target(places, pd.TargetInfo(None, None))) == 4          # nothing known: nothing dropped


def test_the_targets_kind_and_grounds_come_from_its_osm_record():
    info = pd.describe_target("W1", lookup=lambda ref: {"category": "historic", "type": "castle",
                                                        "boundingbox": ["18.51", "18.52", "73.85", "73.86"]})
    assert info.kind == ("historic", "castle") and info.bbox == (18.51, 18.52, 73.85, 73.86)
    assert pd.describe_target(None) == pd.TargetInfo(None, None)
    assert pd.describe_target("W1", lookup=lambda ref: (_ for _ in ()).throw(OSError("down"))).kind is None


def test_stored_places_inside_the_targets_grounds_are_not_recommended(db, monkeypatch):
    target = place(db, "Campus")
    inside_lat, inside_lon = km_north(0.2)
    dept = place(db, "Department", km=0.2)
    assess(db, dept, 90)
    outside = place(db, "Other College", km=3)
    assess(db, outside, 80)
    assess(db, target, 50)
    lat, lon = km_north(0)
    monkeypatch.setattr(rec, "describe", lambda ref: pd.TargetInfo(None, (lat - 0.01, lat + 0.01, lon - 0.01, lon + 0.01)))
    names = [a.name for a in rec.find_alternatives(db, target.id, radius_km=5).alternatives]
    assert names == ["Other College"]
