"""
SQLAlchemy models — the actual database tables.
"""

from datetime import datetime

from geoalchemy2 import Geography
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean, Column, Computed, DateTime, Float, ForeignKey, Integer, JSON, String,
)

from app.database import Base


class Location(Base):
    __tablename__ = "locations"

    id = Column(String, primary_key=True)  # our own id, e.g. "loc_ab12cd34ef56"

    # OpenStreetMap identity of the place, e.g. "W123456" (way), "N42" (node),
    # "R7" (relation). UNIQUE, so the same real-world place can only be
    # stored once no matter how the user phrased the search. NULL (rare:
    # Nominatim gave no OSM id) is exempt from uniqueness in Postgres.
    osm_ref = Column(String, unique=True, nullable=True)

    name = Column(String, nullable=False)
    category = Column(String, nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)

    # Derived by the database from latitude/longitude, never written by
    # application code, so it cannot drift out of sync with them. Powers
    # the "nearby alternatives" search (PostGIS ST_DWithin / ST_Distance).
    # Note PostGIS point order is (longitude, latitude).
    geom = Column(
        Geography(geometry_type="POINT", srid=4326),
        Computed(
            "ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)::geography",
            persisted=True,
        ),
    )

    address = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class Evidence(Base):
    """
    One row per web-evidence-retrieval run for a location. Re-running the
    agent later adds a new row rather than overwriting — Evidence Fusion
    (later) decides how to combine them; for now we keep every run.
    """
    __tablename__ = "evidence"

    id = Column(Integer, primary_key=True, autoincrement=True)
    location_id = Column(String, ForeignKey("locations.id"), nullable=False, index=True)
    osm_tags = Column(JSON, nullable=True)       # list of {"key": ..., "value": ...}
    image_urls = Column(JSON, nullable=True)     # list of strings
    text_snippets = Column(JSON, nullable=True)  # list of strings
    # What each source did, e.g. {"osm": "ok (looked up W1)", "web_text":
    # "unavailable: ..."}. NULL on rows collected before this existed.
    source_status = Column(JSON, nullable=True)
    # Full text for the text model: [{"text", "source", "url", "context"}]
    # from result pages and the official website. NULL on rows collected
    # before Step 2 (those are collected again).
    sentences = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class Assessment(Base):
    """
    One row per finished assessment run of a location. The full report
    (scores, observations, explanations, warnings) is stored as JSON so an
    old assessment can be shown exactly as it was produced; the two scores
    are duplicated into plain columns for cheap sorting/filtering later
    (e.g. ranking nearby alternatives).

    Only `complete` assessments (no agent failed or was skipped) are ever
    served from cache.
    """
    __tablename__ = "assessments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    location_id = Column(String, ForeignKey("locations.id"), nullable=False, index=True)
    overall_score = Column(Float, nullable=False)
    confidence_score = Column(Float, nullable=False)
    complete = Column(Boolean, nullable=False, default=True)
    report = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class GuidelineClause(Base):
    """
    The RAG corpus: one row per clause of the Harmonised Guidelines 2021,
    with its MiniLM embedding (384 numbers, pgvector). Static reference
    data, rebuilt by scripts/build_guideline_index.py; the RAG agent finds
    the clauses nearest to a question with pgvector's cosine distance (<=>).
    """
    __tablename__ = "guideline_clauses"

    id = Column(String, primary_key=True)        # clause id, e.g. "3.10.6" or "4.9.2#2"
    section = Column(String, nullable=False)
    title = Column(String, nullable=False)
    page = Column(Integer, nullable=True)
    text = Column(String, nullable=False)
    embedding = Column(Vector(384), nullable=False)
    model = Column(String, nullable=False)       # which embedding model made the vector


class Feedback(Base):
    """
    A visitor's report about one feature of a place, from the app's
    "Report what you saw" form: the place HAS the feature (present) or
    DOESN'T (absent). Reports become "user" observations, a separate
    evidence source in scoring (scripts never delete them).
    """
    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True, autoincrement=True)
    location_id = Column(String, ForeignKey("locations.id"), nullable=False, index=True)
    feature = Column(String, nullable=False)           # a key of app.features.FEATURES
    verdict = Column(String, nullable=False)           # "present" | "absent"
    comment = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
