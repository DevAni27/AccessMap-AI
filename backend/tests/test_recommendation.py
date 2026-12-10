"""Nearby alternatives and the place list, against the real PostGIS database
(inside a rolled-back transaction). Test places use their own category so
real rows in the database can never appear in the results."""

import itertools
from datetime import datetime, timedelta

import pytest

from app.models import Assessment, Location

CAT = "TEST-recommend"
BASE = (18.5204, 73.8567)            # central Pune
_ids = itertools.count(1)


def km_north(km):
    return BASE[0] + km / 111.2, BASE[1]


def place(db, name, km=0.0, category=CAT):
    lat, lon = km_north(km)
    loc = Location(id=f"loc_rectest{next(_ids):05d}", name=name, category=category,
                   latitude=lat, longitude=lon, address="Pune")
    db.add(loc)
    db.flush()
    return loc


def assess(db, loc, score, level="moderate", confidence=50.0, complete=True, verified=(), barriers=(),
           categories=None, age_days=0):
    report = {"scoring": {
        "evidence_level": level, "verified_features": list(verified), "barrier_features": list(barriers),
        "category_scores": [{"category": c, "label": c, "score": s, "weight": 0.25, "confidence": 0.5, "assessed": True}
                            for c, s in (categories or {}).items()],
    }}
    row = Assessment(location_id=loc.id, overall_score=score, confidence_score=confidence, complete=complete,
                     report=report, created_at=datetime.utcnow() - timedelta(days=age_days))
    db.add(row)
    db.flush()
    return row


def alternatives(client, loc, **params):
    r = client.get(f"/locations/{loc.id}/alternatives", params=params)
    assert r.status_code == 200, r.text
    return r.json()


def test_better_places_nearby_are_suggested_best_first(client, db):
    target = place(db, "Target")
    assess(db, target, 40)
    good = place(db, "Good", km=2)
    assess(db, good, 70)
    best = place(db, "Best", km=5)
    assess(db, best, 85)
    worse = place(db, "Worse", km=1)
    assess(db, worse, 30)

    body = alternatives(client, target)
    assert [a["name"] for a in body["alternatives"]] == ["Best", "Good"]
    assert body["target"]["overall_score"] == 40 and body["note"] is None
    good_alt = body["alternatives"][1]
    assert good_alt["distance_km"] == pytest.approx(2.0, abs=0.05)
    assert good_alt["score_difference"] == 30


def test_radius_category_and_self_are_respected(client, db):
    target = place(db, "Target")
    assess(db, target, 40)
    assess(db, place(db, "Far", km=12), 90)
    assess(db, place(db, "Other kind", km=1, category="TEST-other"), 90)
    near = place(db, "Near", km=3)
    assess(db, near, 60)

    assert [a["name"] for a in alternatives(client, target)["alternatives"]] == ["Near"]
    assert [a["name"] for a in alternatives(client, target, radius_km=15)["alternatives"]] == ["Far", "Near"]


def test_insufficient_evidence_and_unassessed_places_are_never_suggested(client, db):
    target = place(db, "Target")
    assess(db, target, 40)
    assess(db, place(db, "No evidence", km=1), 90, level="insufficient")
    place(db, "Never assessed", km=1)
    body = alternatives(client, target)
    assert body["alternatives"] == [] and "No assessed more accessible TEST-recommend" in body["note"]


def test_unassessed_target_gets_every_assessed_neighbour(client, db):
    target = place(db, "Target")
    assess(db, place(db, "A", km=1), 30)
    assess(db, place(db, "B", km=2), 60)
    body = alternatives(client, target)
    assert [a["name"] for a in body["alternatives"]] == ["B", "A"]
    assert body["alternatives"][0]["score_difference"] is None and body["target"]["overall_score"] is None


def test_better_only_can_be_switched_off_and_limit_applies(client, db):
    target = place(db, "Target")
    assess(db, target, 50)
    for i, s in enumerate([20, 30, 40, 60]):
        assess(db, place(db, f"P{s}", km=i + 1), s)
    assert [a["name"] for a in alternatives(client, target)["alternatives"]] == ["P60"]
    names = [a["name"] for a in alternatives(client, target, better_only=False, limit=2)["alternatives"]]
    assert names == ["P60", "P40"]


def test_equal_scores_are_not_better(client, db):
    target = place(db, "Target")
    assess(db, target, 50)
    assess(db, place(db, "Same", km=1), 50)
    assert alternatives(client, target)["alternatives"] == []


def test_a_point_or_two_higher_is_not_more_accessible(client, db):
    target = place(db, "Target")
    assess(db, target, 50)
    assess(db, place(db, "Barely", km=1), 52.9)          # within the noise of the evidence
    assess(db, place(db, "Clearly", km=2), 54)
    body = alternatives(client, target)
    assert [a["name"] for a in body["alternatives"]] == ["Clearly"]
    assert body["alternatives"][0]["reasons"][0] == "scores +4 points higher (54 vs 50)"


def test_ties_break_on_confidence_then_distance(client, db):
    target = place(db, "Target")
    assess(db, target, 10)
    assess(db, place(db, "Far sure", km=4), 70, confidence=80)
    assess(db, place(db, "Near unsure", km=1), 70, confidence=40)
    assess(db, place(db, "Near sure", km=2), 70, confidence=80)
    assert [a["name"] for a in alternatives(client, target)["alternatives"]] == ["Near sure", "Far sure", "Near unsure"]


def test_latest_complete_assessment_is_used_over_newer_incomplete(client, db):
    target = place(db, "Target")
    assess(db, target, 40)
    alt = place(db, "Alt", km=1)
    assess(db, alt, 30, age_days=5)
    assess(db, alt, 80, age_days=2)                       # latest complete
    assess(db, alt, 20, complete=False, age_days=0)       # newer but incomplete
    (a,) = alternatives(client, target)["alternatives"]
    assert a["overall_score"] == 80 and a["complete"] is True


def test_reasons_explain_the_suggestion(client, db):
    target = place(db, "Target")
    assess(db, target, 40, verified=["ramp"], categories={"entrance": 30, "restroom": 50})
    alt = place(db, "Alt", km=1.5)
    assess(db, alt, 75, verified=["ramp", "lift_or_elevator_sign"], categories={"entrance": 80, "restroom": 55})
    (a,) = alternatives(client, target)["alternatives"]
    assert a["reasons"] == ["scores +35 points higher (75 vs 40)", "verified: lift / elevator",
                            "better step-free entrance (80 vs 30)", "1.5 km away, moderate evidence"]


def test_small_category_differences_are_not_reasons(client, db):
    target = place(db, "Target")
    assess(db, target, 40, categories={"entrance": 30, "restroom": 50})
    alt = place(db, "Alt", km=1)
    assess(db, alt, 75, categories={"entrance": 39.9, "restroom": 60})
    (a,) = alternatives(client, target)["alternatives"]
    assert a["reasons"] == ["scores +35 points higher (75 vs 40)", "better accessible restroom (60 vs 50)",
                            "1.0 km away, moderate evidence"]


def test_unknown_location_is_404_and_bad_params_are_422(client, db):
    assert client.get("/locations/loc_nope/alternatives").status_code == 404
    target = place(db, "Target")
    assert client.get(f"/locations/{target.id}/alternatives", params={"radius_km": 0}).status_code == 422
    assert client.get(f"/locations/{target.id}/alternatives", params={"limit": 0}).status_code == 422


def test_place_list_has_latest_scores_best_first_and_unassessed_last(client, db):
    a = place(db, "Alpha", km=1)
    assess(db, a, 30, verified=["ramp"])
    b = place(db, "Beta", km=2)
    assess(db, b, 70)
    place(db, "Gamma", km=3)
    r = client.get("/places", params={"category": CAT})
    assert r.status_code == 200
    rows = r.json()
    assert [p["name"] for p in rows] == ["Beta", "Alpha", "Gamma"]
    assert rows[1]["verified_features"] == ["ramp"] and rows[1]["evidence_level"] == "moderate"
    assert rows[2]["overall_score"] is None and rows[2]["assessment_id"] is None


def test_place_list_without_category_includes_everything(client, db):
    place(db, "Zeta")
    names = [p["name"] for p in client.get("/places").json()]
    assert "Zeta" in names


def test_long_feature_lists_are_shortened(client, db):
    target = place(db, "Target")
    assess(db, target, 10)
    assess(db, place(db, "Alt", km=1), 90, verified=["ramp", "lift_or_elevator_sign", "handrail",
                                                      "accessible_toilet_sign", "accessible_parking_sign"])
    (a,) = alternatives(client, target)["alternatives"]
    assert a["reasons"][1] == "verified: ramp, lift / elevator, handrails and 2 more"
