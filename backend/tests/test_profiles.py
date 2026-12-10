"""Personal accessibility profiles: the same evidence and category scores,
weighted for what matters to a wheelchair user, an elderly visitor with a
walker, or a parent with a stroller."""

import pytest

from app.agents.contracts import CategoryScore, Observation, ScoringInput, ScoringOutput
from app.agents.scoring import profile_score, profile_scores, score_location
from app.features import DEFAULT_PROFILE, PROFILES, SCORING_CATEGORIES
from app.schemas import PlaceSummary
from tests.test_recommendation import alternatives, assess, place


def obs(feature, status="detected", source="osm", confidence=0.9):
    return Observation(feature=feature, status=status, source=source, confidence=confidence, evidence="x")


def scored(*observations):
    return score_location(ScoringInput(location_id="p", category="mall", observations=list(observations)))


def categories(**scores):
    return [CategoryScore(category=k, label=k, score=scores.get(k, 50.0), weight=c.weight,
                          confidence=0.6 if k in scores else 0.0, assessed=k in scores)
            for k, c in SCORING_CATEGORIES.items()]


def test_every_profile_weights_every_category_and_sums_to_one():
    assert DEFAULT_PROFILE == "wheelchair" and set(PROFILES) == {"wheelchair", "walker", "stroller"}
    for p in PROFILES.values():
        assert set(p.weights) == set(SCORING_CATEGORIES)
        assert sum(p.weights.values()) == pytest.approx(1.0)
        assert p.label and p.description


def test_the_wheelchair_profile_is_the_overall_score():
    out = scored(obs("stairs"), obs("ramp"), obs("accessible_toilet_sign", source="text", confidence=0.7))
    wheel = next(p for p in out.profiles if p.profile == "wheelchair")
    assert wheel.score == out.overall_score and wheel.confidence == out.confidence_score
    assert wheel.evidence_level == out.evidence_level
    assert [p.profile for p in out.profiles] == list(PROFILES)


def test_profiles_weigh_the_same_evidence_differently():
    cats = categories(seating=100.0, entrance=20.0)
    by = {p.profile: p for p in profile_scores(cats)}
    # seating does not count for a stroller, counts most for a walker
    assert by["walker"].score > by["wheelchair"].score > by["stroller"].score
    no_seating = {p.profile: p for p in profile_scores(categories(entrance=20.0))}
    assert no_seating["stroller"].score == by["stroller"].score
    assert no_seating["walker"].score < by["walker"].score


def test_profile_confidence_follows_its_own_weights():
    by = {p.profile: p for p in profile_scores(categories(seating=90.0))}
    assert by["stroller"].confidence == 0.0 and by["stroller"].evidence_level == "insufficient"
    assert by["walker"].confidence == pytest.approx(100 * 0.15 * 0.6)


def test_dicts_and_missing_categories_are_handled():
    as_dicts = [c.model_dump() for c in categories(ramp_or_lift=80.0)]
    assert profile_scores(as_dicts) == profile_scores(categories(ramp_or_lift=80.0))
    only_one = profile_scores([{"category": "entrance", "score": 100.0, "confidence": 1.0}])
    wheel = next(p for p in only_one if p.profile == "wheelchair")
    assert wheel.score == pytest.approx(0.25 * 100 + 0.75 * 50)      # the rest is neutral


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError, match="unknown profile"):
        profile_score(categories(), "skateboard")
    assert profile_score(categories(entrance=80.0), "stroller").profile == "stroller"


def test_stored_assessments_without_profiles_get_them_on_load():
    data = scored(obs("ramp")).model_dump()
    data.pop("profiles")
    again = ScoringOutput(**data)
    assert [p.profile for p in again.profiles] == list(PROFILES)
    summary = PlaceSummary(location_id="x", name="X", category="mall", latitude=18.5, longitude=73.8,
                           overall_score=again.overall_score, category_scores=again.category_scores)
    assert summary.score_for(None) == again.overall_score
    assert summary.score_for("walker") == next(p.score for p in again.profiles if p.profile == "walker")
    assert PlaceSummary(location_id="y", name="Y", category="mall", latitude=0, longitude=0).profiles == []


def full(**scores):
    return {k: scores.get(k, 50.0) for k in SCORING_CATEGORIES}


def test_alternatives_can_be_ranked_for_a_profile(client, db):
    target = place(db, "Target")
    assess(db, target, 50, categories=full())
    seats = place(db, "Seats", km=1)            # great seating and paths, poor entrance
    assess(db, seats, 48, categories=full(seating=100.0, pathway=80.0, entrance=20.0))
    door = place(db, "Door", km=2)              # great entrance and lift, no seating
    assess(db, door, 63.5, categories=full(entrance=90.0, ramp_or_lift=80.0, seating=0.0))

    default = alternatives(client, target)      # wheelchair: Seats (48) is not better than 50
    assert [a["name"] for a in default["alternatives"]] == ["Door"]
    walker = alternatives(client, target, profile="walker")
    assert [a["name"] for a in walker["alternatives"]] == ["Seats", "Door"]
    top = walker["alternatives"][0]
    assert any("for the elderly / walker or crutches profile" in r for r in top["reasons"])
    assert top["score_difference"] == pytest.approx(
        next(p["score"] for p in top["profiles"] if p["profile"] == "walker") - 50.0, abs=0.11)
    stroller = alternatives(client, target, profile="stroller")
    assert [a["name"] for a in stroller["alternatives"]] == ["Door"]     # Seats is worse for a stroller


def test_profile_endpoints(client, db):
    body = client.get("/profiles").json()
    assert [p["key"] for p in body] == list(PROFILES)
    assert [p["default"] for p in body] == [True, False, False]
    assert body[2]["weights"]["seating"] == 0.0
    target = place(db, "Target")
    assess(db, target, 50, categories=full())
    assert client.get(f"/locations/{target.id}/alternatives", params={"profile": "bogus"}).status_code == 422
    assert client.get("/places", params={"profile": "bogus"}).status_code == 422
    listed = client.get("/places", params={"profile": "walker", "category": "TEST-recommend"}).json()
    assert listed[0]["profiles"] and listed[0]["name"] == "Target"
