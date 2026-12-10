"""Visitor reports: stored, turned into 'user' evidence, and the place is
re-scored at once without re-running the web search or the models."""

from datetime import datetime, timedelta

import pytest

from app.agents.contracts import LocationResolutionOutput, Observation, TextAnalysisOutput, WebEvidenceOutput
from app.models import Feedback
from app.services import assessment as svc
from app.services import evidence as evidence_service
from app.services import feedback as fb
from app.services import location_store
from tests.test_orchestrator import agents  # noqa: F401  (fixture)


def row(feature, verdict, comment=None, minutes=0):
    return Feedback(location_id="l", feature=feature, verdict=verdict, comment=comment,
                    created_at=datetime(2026, 12, 9) + timedelta(minutes=minutes))


def test_reports_become_one_user_observation_per_verdict_growing_with_agreement():
    obs = fb.feedback_observations([row("ramp", "present", "steel ramp at gate 2"), row("ramp", "present", minutes=5),
                                    row("ramp", "absent", "ramp is blocked by bikes"), row("warp", "present")])
    by = {(o.feature, o.status): o for o in obs}
    assert set(by) == {("ramp", "detected"), ("ramp", "not_detected")}
    yes = by[("ramp", "detected")]
    assert yes.source == "user" and yes.confidence == 0.7 and yes.evidence == '2 visitor reports: has it — "steel ramp at gate 2"'
    assert by[("ramp", "not_detected")].confidence == 0.6


@pytest.mark.parametrize("n, conf", [(1, 0.6), (3, 0.8), (9, 0.95)])
def test_confidence_is_capped(n, conf):
    assert fb.confidence_for(n) == conf


@pytest.fixture
def place(client, monkeypatch, agents):
    monkeypatch.setattr(location_store, "resolve_location", lambda inp: LocationResolutionOutput(
        location_id="loc_fbtest00001", name="Feedback Place", category="TEST-recommend", latitude=18.53,
        longitude=73.85, address="Pune", osm_ref="TEST-FEEDBACK-1"))
    fetches = []
    monkeypatch.setattr(evidence_service, "fetch_web_evidence", lambda inp: fetches.append(1) or WebEvidenceOutput(
        location_id=inp.location_id, osm_tags=[], image_urls=[], text_snippets=["x"], source_status={"osm": "ok"}))
    body = client.post("/assess", json={"query": "feedback place"}).json()
    return {"id": body["location"]["location_id"], "first": body, "fetches": fetches, "agents": agents}


def test_a_report_rescores_without_searching_or_rerunning_the_models(client, place):
    calls_before = list(place["agents"]["calls"])
    r = client.post(f"/locations/{place['id']}/feedback",
                    json={"feature": "handrail", "verdict": "present", "comment": "rails on both sides"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["assessment_id"] != place["first"]["assessment_id"] and body["cached"] is False
    assert place["fetches"] == [1] and place["agents"]["calls"] == calls_before      # nothing re-run
    assert "handrail" in body["scoring"]["verified_features"]
    user = [o for o in body["observations"] if o["source"] == "user"]
    assert user[0]["evidence"] == '1 visitor report: has it — "rails on both sides"'
    steps = {t["agent"]: t for t in body["trace"]}
    assert steps["Text analysis"]["status"] == "skipped" and "reused" in steps["Text analysis"]["detail"]
    assert steps["User feedback"]["status"] == "ok"
    # the text findings of the first assessment are still there
    assert {o["source"] for o in body["observations"]} >= {"text", "user"}


def test_reports_are_listed_newest_first_and_validated(client, place):
    pid = place["id"]
    client.post(f"/locations/{pid}/feedback", json={"feature": "ramp", "verdict": "absent"})
    client.post(f"/locations/{pid}/feedback", json={"feature": "lift_or_elevator_sign", "verdict": "present"})
    listed = client.get(f"/locations/{pid}/feedback").json()
    assert [x["feature"] for x in listed][:2] == ["lift_or_elevator_sign", "ramp"]
    assert client.post(f"/locations/{pid}/feedback", json={"feature": "ramp", "verdict": "maybe"}).status_code == 422
    assert client.post(f"/locations/{pid}/feedback", json={"feature": "warp", "verdict": "present"}).status_code == 422
    assert client.post("/locations/loc_nope/feedback", json={"feature": "ramp", "verdict": "present"}).status_code == 404


def test_a_full_reassessment_keeps_the_visitor_reports(client, place):
    pid = place["id"]
    client.post(f"/locations/{pid}/feedback", json={"feature": "accessible_seating", "verdict": "present"})
    again = client.post(f"/locations/{pid}/assess", params={"refresh": "true"}).json()
    assert any(o["source"] == "user" and o["feature"] == "accessible_seating" for o in again["observations"])
