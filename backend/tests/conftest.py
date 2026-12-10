"""
Shared test fixtures.

API tests run against the real database (PostGIS behaviour is part of what
we are testing) but inside a transaction that is rolled back afterwards,
so they never leave rows behind. External services (Nominatim, ddgs,
Wikimedia, Gemini) are always replaced with fakes — tests need no network.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from app.database import engine, get_db
from app.main import app


@pytest.fixture(scope="session")
def _schema_is_current():
    columns = {c["name"] for c in inspect(engine).get_columns("locations")} \
        if inspect(engine).has_table("locations") else set()
    if "osm_ref" not in columns:
        pytest.exit(
            "Database schema is out of date. Run `python scripts/reset_db.py` first.",
            returncode=2,
        )
    evidence_columns = {c["name"] for c in inspect(engine).get_columns("evidence")}
    if "source_status" not in evidence_columns:
        pytest.exit(
            "The evidence table lacks source_status. Run `python scripts/create_tables.py` first.",
            returncode=2,
        )
    if "sentences" not in evidence_columns:
        pytest.exit(
            "The evidence table lacks sentences. Run `python scripts/create_tables.py` first.",
            returncode=2,
        )
    if not inspect(engine).has_table("feedback"):
        pytest.exit(
            "The feedback table is missing. Run `python scripts/create_tables.py` first.",
            returncode=2,
        )
    if not inspect(engine).has_table("guideline_clauses"):
        pytest.exit(
            "The guideline_clauses table is missing. Run `python scripts/create_tables.py` first.",
            returncode=2,
        )
    if not inspect(engine).has_table("assessments"):
        pytest.exit(
            "The assessments table is missing. Run `python scripts/create_tables.py` first.",
            returncode=2,
        )


@pytest.fixture(autouse=True)
def _keyword_text_reader(monkeypatch):
    """Tests never load the real 740 MB text model by accident: the text
    agent gets the fast keyword reader unless a test passes its own reader."""
    from app.agents import text_analysis
    monkeypatch.setattr(text_analysis, "_reader", text_analysis.KeywordReader())


class _NoDetections:
    def detect(self, images):
        return [[] for _ in images]


class _EveryPhotoIsABuilding:
    def classify(self, images):
        return [("exterior", 0.9, "a portrait") for _ in images]


@pytest.fixture(autouse=True)
def _no_real_photo_models(monkeypatch):
    """Tests never load YOLO or CLIP: a detector that finds nothing and a
    scene model that keeps every photo, unless a test passes its own."""
    from app.agents import image_analysis
    monkeypatch.setattr(image_analysis, "_detector", _NoDetections())
    monkeypatch.setattr(image_analysis, "_scenes", _EveryPhotoIsABuilding())


@pytest.fixture(autouse=True)
def _bm25_guideline_retriever(monkeypatch):
    """Tests never download MiniLM or the cross-encoder: the RAG agent gets
    the BM25-only retriever unless a test passes its own."""
    from app.agents import rag_verification
    from app.agents.guidelines import HybridRetriever, get_index
    try:
        monkeypatch.setattr(rag_verification, "_retriever", HybridRetriever(get_index()))
    except Exception:
        pass                                          # no corpus: tests that need it say so


@pytest.fixture(autouse=True)
def _no_real_image_search(monkeypatch):
    """Tests never search the web for photos: the image search finds nothing
    unless a test gives it results."""
    from app.agents import web_evidence
    monkeypatch.setattr(web_evidence, "_image_search", lambda query: [])


@pytest.fixture(autouse=True)
def _no_real_place_discovery(monkeypatch):
    """Tests never query OpenStreetMap: the discovery agent finds nothing
    unless a test gives it places."""
    from app.agents import place_discovery
    monkeypatch.setattr(place_discovery, "_post", lambda url, query: {"elements": []})
    monkeypatch.setattr(place_discovery, "_nominatim", lambda params: [])
    from app.services import recommendation
    monkeypatch.setattr(recommendation, "describe", lambda osm_ref: place_discovery.TargetInfo(None, None))


@pytest.fixture
def db(_schema_is_current):
    connection = engine.connect()
    outer = connection.begin()
    # Commits inside the app only release a SAVEPOINT, so the outer
    # transaction can still be rolled back at the end of the test.
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        outer.rollback()
        connection.close()


@pytest.fixture
def client(db):
    app.dependency_overrides[get_db] = lambda: db
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()
