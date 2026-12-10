"""The LangGraph orchestration: parallel analysis branches, the agent
timeline, and the conditional 'low score -> find alternatives' edge."""

import pytest

from app.agents import place_discovery as pd
from app.agents.contracts import (ImageAnalysisOutput, LocationResolutionOutput, Observation, OSMTag,
                                  RAGVerificationOutput, TextAnalysisOutput)
from app.services import assessment as svc
from tests.test_recommendation import CAT, assess, km_north, place


def obs(feature, status="detected", confidence=0.9, source="text"):
    return Observation(feature=feature, status=status, confidence=confidence, source=source, evidence="e")


GOOD = [obs(f) for f in ("accessible_entrance", "ramp", "lift_or_elevator_sign", "accessible_toilet_sign",
                         "accessible_parking_sign", "accessible_internal_movement", "accessible_seating")]
BAD = [obs("accessible_entrance", "not_detected"), obs("stairs"), obs("lift_or_elevator_sign", "not_detected")]


@pytest.fixture
def agents(monkeypatch):
    state = {"text": GOOD, "calls": []}
    monkeypatch.setattr(svc, "analyze_text", lambda inp: state["calls"].append("text") or TextAnalysisOutput(
        location_id=inp.location_id, observations=state["text"], sentences_read=12))
    monkeypatch.setattr(svc, "_analyze_images", lambda inp: state["calls"].append("images") or ImageAnalysisOutput(
        location_id=inp.location_id, features={}, processed_image_count=1))
    monkeypatch.setattr(svc, "_verify_against_guidelines",
                        lambda inp: RAGVerificationOutput(location_id=inp.location_id, explanations=[]))
    return state


def loc(location_id="loc_graph", category=CAT):
    lat, lon = km_north(0)
    return LocationResolutionOutput(location_id=location_id, name="Graph Place", category=category,
                                    latitude=lat, longitude=lon, address="Pune")


def test_every_agent_appears_in_the_timeline_in_graph_order(agents):
    r = svc.run_pipeline(loc(), [OSMTag(key="wheelchair", value="yes")], ["https://x/a.jpg"], ["s"])
    names = [s.agent for s in r.trace]
    assert set(names[:3]) == {"Text analysis", "Image analysis", "User feedback"}     # the parallel branches
    assert names[3:] == ["Evidence fusion & scoring", "Guideline RAG", "Recommendation"]
    text = next(s for s in r.trace if s.agent == "Text analysis")
    assert text.status == "ok" and "12 sentences read" in text.detail
    assert next(s for s in r.trace if s.agent == "User feedback").status == "skipped"
    assert sorted(agents["calls"]) == ["images", "text"]


def test_observations_from_parallel_branches_are_all_scored(agents):
    fb = [obs("handrail", source="user")]
    r = svc.run_pipeline(loc(), [], [], ["s"], feedback_observations=fb)
    assert {o.source for o in r.observations} == {"text", "user"}
    assert "handrail" in r.scoring.verified_features


def test_a_good_score_takes_the_no_recommendation_edge(agents):
    r = svc.run_pipeline(loc(), [], [], ["s"])
    assert r.scoring.overall_score >= svc.RECOMMEND_BELOW
    assert r.recommendation.triggered is False and r.trace[-1].status == "skipped"


def test_a_low_score_without_a_database_is_flagged_but_not_searched(agents):
    agents["text"] = BAD
    r = svc.run_pipeline(loc(), [], [], ["s"])
    assert r.scoring.overall_score < svc.RECOMMEND_BELOW
    assert r.recommendation.triggered and "no database" in r.recommendation.reason and r.complete


def test_a_low_score_finds_better_places_nearby(agents, db):
    agents["text"] = BAD
    target = place(db, "Low Place")
    better = place(db, "Better Place", km=2)
    assess(db, better, 80)
    r = svc.run_pipeline(loc(target.id), [], [], ["s"], db=db, location_db_id=target.id)
    assert [a.name for a in r.recommendation.alternatives] == ["Better Place"]
    assert r.recommendation.alternatives[0].score_difference == pytest.approx(80 - r.scoring.overall_score)
    assert r.recommendation.discovered == 0


def test_with_nothing_stored_the_discovery_agent_is_asked_and_cannot_recurse(agents, db, monkeypatch):
    agents["text"] = BAD
    target = place(db, "Lonely Place")
    lat, lon = km_north(1)
    found = [pd.DiscoveredPlace(osm_ref="TEST-GRAPH-N1", name="Found Place", category=CAT, latitude=lat,
                                longitude=lon, distance_m=1000)]
    monkeypatch.setattr(pd, "nearby_places", lambda *a, **k: found)
    nested = []

    def fake_assess(db_, location, refresh=False, recommend=True):
        nested.append(recommend)
        assess(db_, location, 85)

    monkeypatch.setattr(svc, "assess_location", fake_assess)
    r = svc.run_pipeline(loc(target.id), [], [], ["s"], db=db, location_db_id=target.id)
    assert nested == [False]                                   # the neighbour is assessed WITHOUT recommendations
    assert r.recommendation.discovered == 1 and r.recommendation.assessed == ["Found Place"]
    assert [a.name for a in r.recommendation.alternatives] == ["Found Place"]


def test_assess_location_records_evidence_retrieval_first(client, db, monkeypatch, agents):
    from app.agents.contracts import WebEvidenceOutput
    from app.services import evidence as evidence_service, location_store
    monkeypatch.setattr(location_store, "resolve_location", lambda inp: LocationResolutionOutput(
        location_id="loc_graphapi01", name="Graph Api Place", category=CAT, latitude=18.53, longitude=73.85,
        address="Pune", osm_ref="TEST-GRAPH-API"))
    monkeypatch.setattr(evidence_service, "fetch_web_evidence", lambda inp: WebEvidenceOutput(
        location_id=inp.location_id, osm_tags=[], image_urls=[], text_snippets=["x"], source_status={"osm": "ok"}))
    body = client.post("/assess", json={"query": "graph api place"}).json()
    assert body["trace"][0]["agent"] == "Web evidence retrieval"
    assert body["recommendation"]["triggered"] is False and body["pipeline_version"] == svc.pipeline_version()


def test_retraining_a_model_changes_the_pipeline_version(tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "MODELS_DIR", tmp_path)
    assert svc.pipeline_version() == svc.PIPELINE_VERSION
    (tmp_path / "text_nli").mkdir()
    meta = tmp_path / "text_nli" / "meta.json"
    meta.write_text("{}")
    import os
    os.utime(meta, (1_000_000, 1_000_000))
    first = svc.pipeline_version()
    os.utime(meta, (2_000_000, 2_000_000))
    assert first == f"{svc.PIPELINE_VERSION}+text-1000000" and svc.pipeline_version() != first
