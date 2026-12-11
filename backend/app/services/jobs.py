"""
Live assessments: the app starts one, then polls it and shows each agent
the moment it starts and finishes (the LangGraph run is streamed).

Jobs live in memory (this is one server process); each runs in a worker
thread with its own database session. Old jobs are forgotten after an hour.
"""

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from app.schemas import AgentStep
from app.services.errors import ServiceError

KEEP_SECONDS = 3600
_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="assess")


def _forget_old() -> None:
    cutoff = time.time() - KEEP_SECONDS
    for job_id in [j for j, v in _jobs.items() if v["started"] < cutoff]:
        _jobs.pop(job_id, None)


def get(job_id: str) -> dict:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            raise ServiceError(404, f"No assessment job {job_id!r}")
        return {**job, "steps": list(job["steps"]), "elapsed": round(time.time() - job["started"], 1)}


def _add_step(job_id: str, step: AgentStep) -> None:
    """A 'running' step is replaced by the same agent's next step."""
    with _lock:
        steps = _jobs[job_id]["steps"]
        for i, old in enumerate(steps):
            if old["agent"] == step.agent and old["status"] == "running":
                steps[i] = step.model_dump()
                return
        steps.append(step.model_dump())


def start(query: str, refresh: bool, session_factory=None, resolve=None, assess=None,
          location_id: str | None = None) -> str:
    """Start assessing `query` (or the stored place `location_id`) in the
    background; returns the job id."""
    job_id = uuid.uuid4().hex[:12]
    with _lock:
        _forget_old()
        _jobs[job_id] = {"id": job_id, "query": query, "status": "running", "steps": [], "result": None,
                         "error": None, "started": time.time()}
    _pool.submit(_run, job_id, query, refresh, session_factory, resolve, assess, location_id)
    return job_id


def _run(job_id, query, refresh, session_factory, resolve, assess, location_id=None) -> None:
    from app.database import SessionLocal
    from app.services import assessment
    from app.services.location_store import get_location, resolve_and_store
    session_factory = session_factory or SessionLocal
    resolve = resolve or resolve_and_store
    assess = assess or assessment.assess_location
    progress = lambda step: _add_step(job_id, step)               # noqa: E731
    try:
        with session_factory() as db:
            t0 = time.time()
            if location_id:
                location = get_location(db, location_id)
                progress(AgentStep(agent="Location resolution", status="ok", seconds=0.0,
                                   detail=f"{location.name} · {location.category.replace('_', ' ')} · OSM "
                                          f"{location.osm_ref or 'by coordinates'} (already pinned)"))
            else:
                progress(AgentStep(agent="Location resolution", status="running",
                                   detail=f"finding “{query}” on OpenStreetMap (Nominatim, limited to Pune)"))
                resolved, created = resolve(db, query)
                progress(AgentStep(agent="Location resolution", status="ok", seconds=round(time.time() - t0, 2),
                                   detail=f"{resolved.name} · {resolved.category.replace('_', ' ')} · OSM "
                                          f"{resolved.osm_ref or 'by coordinates'}" + (" · new place" if created else "")))
                location = get_location(db, resolved.location_id)
            result = assess(db, location, refresh=refresh, progress=progress)
            payload = result.model_dump(mode="json")
        with _lock:
            _jobs[job_id].update(status="done", result=payload)
    except ServiceError as e:
        with _lock:
            _jobs[job_id].update(status="failed", error=e.detail)
    except Exception as e:                       # shown in the app instead of a silent spinner
        with _lock:
            _jobs[job_id].update(status="failed", error=f"{type(e).__name__}: {e}")
