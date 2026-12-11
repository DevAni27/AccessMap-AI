"""Live assessments: the graph is streamed and each agent is reported as it
starts and finishes; the app polls a job for the timeline and the result."""

import time

from app.agents.contracts import OSMTag
from app.schemas import AgentStep
from app.services import assessment as svc
from app.services import jobs
from tests.test_orchestrator import BAD, agents, loc  # noqa: F401  (fixture)


def test_streaming_reports_every_agent_and_gives_the_same_result(agents):
    agents["text"] = BAD
    tags = [OSMTag(key="wheelchair", value="no")]
    plain = svc.run_pipeline(loc(), tags, [], ["s"])
    seen: list[AgentStep] = []
    live = svc.run_pipeline(loc(), tags, [], ["s"], progress=seen.append)
    assert live.scoring == plain.scoring and [t.agent for t in live.trace] == [t.agent for t in plain.trace]
    running = [s.agent for s in seen if s.status == "running"]
    done = [s.agent for s in seen if s.status != "running"]
    assert running[:3] == list(svc.PARALLEL_AGENTS)                     # the parallel branches start together
    assert "Guideline RAG" in running and "Recommendation" in running
    assert done[-3:] == ["Evidence fusion & scoring", "Guideline RAG", "Recommendation"]
    for agent in running:                                                # every started agent also finishes
        assert seen.index(next(s for s in seen if s.agent == agent and s.status != "running")) > \
            seen.index(next(s for s in seen if s.agent == agent and s.status == "running"))


class FakeResolved:
    name, category, osm_ref, location_id = "Live Place", "mall", "W1", "loc_live"


class FakeSession:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeResult:
    def model_dump(self, mode=None):
        return {"scoring": {"overall_score": 61.0}}


def wait(job_id):
    for _ in range(200):
        job = jobs.get(job_id)
        if job["status"] != "running":
            return job
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_a_job_shows_each_step_then_the_result(monkeypatch):
    monkeypatch.setattr("app.services.location_store.get_location", lambda db, lid: lid)

    def assess(db, location, refresh=False, progress=None):
        progress(AgentStep(agent="Web evidence retrieval", status="running"))
        progress(AgentStep(agent="Web evidence retrieval", status="ok", detail="3 snippets"))
        return FakeResult()
    job_id = jobs.start("live place", False, session_factory=FakeSession,
                        resolve=lambda db, q: (FakeResolved(), True), assess=assess)
    job = wait(job_id)
    assert job["status"] == "done" and job["result"]["scoring"]["overall_score"] == 61.0
    assert [(s["agent"], s["status"]) for s in job["steps"]] == [
        ("Location resolution", "ok"), ("Web evidence retrieval", "ok")]       # "running" replaced in place
    assert "Live Place" in job["steps"][0]["detail"] and "new place" in job["steps"][0]["detail"]


def test_a_failing_job_reports_why(monkeypatch):
    from app.services.errors import ServiceError

    def resolve(db, q):
        raise ServiceError(404, "No place called 'zz' in Pune")
    job = wait(jobs.start("zz", False, session_factory=FakeSession, resolve=resolve, assess=None))
    assert job["status"] == "failed" and job["error"] == "No place called 'zz' in Pune"
    assert job["steps"][0]["status"] == "running"


def test_job_endpoints(client):
    assert client.get("/assess/jobs/nope").status_code == 404
    assert client.post("/assess/start", json={"query": "x"}).status_code == 422        # too short


def test_a_stored_place_can_be_re_assessed_live(monkeypatch):
    class Loc:
        name, category, osm_ref, id = "Stored Place", "college", "W9", "loc_s"
    monkeypatch.setattr("app.services.location_store.get_location", lambda db, lid: Loc())
    calls = []
    job = wait(jobs.start("", True, session_factory=FakeSession, location_id="loc_s",
                          resolve=lambda db, q: calls.append(q),
                          assess=lambda db, location, refresh=False, progress=None: calls.append(refresh) or FakeResult()))
    assert job["status"] == "done" and calls == [True]                      # no OSM search, fresh evidence
    assert "already pinned" in job["steps"][0]["detail"]
