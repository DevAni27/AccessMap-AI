"""
API response schemas.

Why these exist: returning raw SQLAlchemy objects from an endpoint makes
FastAPI try to JSON-encode every column, including `geom`, which is a
PostGIS type with no JSON form (it raised a 500 as soon as a row had a
geom). Response schemas state exactly what leaves the API.
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.agents.contracts import (
    CategoryScore,
    EvidenceSentence,
    GroundedExplanation,
    LocationResolutionOutput,
    Observation,
    OSMTag,
    PhotoAnalysis,
    ProfileScore,
    ScoringOutput,
)


class EvidenceRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    location_id: str
    osm_tags: list[OSMTag]
    image_urls: list[str]
    text_snippets: list[str]
    sentences: list[EvidenceSentence] = []
    source_status: dict[str, str]
    created_at: datetime

    # The JSON columns are nullable in the database; the API always
    # presents "no data" as an empty list, never null.
    @field_validator("osm_tags", "image_urls", "text_snippets", "sentences", mode="before")
    @classmethod
    def _none_to_empty_list(cls, value):
        return [] if value is None else value

    @field_validator("source_status", mode="before")
    @classmethod
    def _none_to_empty_dict(cls, value):
        return {} if value is None else value


class EvidenceSummary(BaseModel):
    """How much raw evidence the assessment was based on."""
    osm_tag_count: int
    image_count: int
    snippet_count: int
    sentence_count: int = 0          # result-page and website sentences
    sentences_read: int = 0          # what the text model actually read (accessibility-related first, capped)
    collected_at: datetime | None = None
    # What each evidence source did ("ok..." or "unavailable: why")
    sources: dict[str, str] = {}


class AgentStep(BaseModel):
    """One step of the LangGraph run, for the report's agent timeline."""
    agent: str
    status: str                     # "ok" | "skipped" | "failed"
    seconds: float = 0.0
    detail: str = ""


class RecommendationOutcome(BaseModel):
    """What the Recommendation agent did automatically after scoring."""
    triggered: bool                 # the score was low enough to look for alternatives
    reason: str
    alternatives: list["Alternative"] = []
    discovered: int = 0             # places found in OpenStreetMap by the discovery agent
    assessed: list[str] = []        # places the discovery agent assessed for this


class AssessmentReport(BaseModel):
    """Everything about one assessment run. Stored as JSON in the database
    and returned as-is by the API."""
    location: LocationResolutionOutput
    scoring: ScoringOutput
    observations: list[Observation]          # the evidence behind every number
    explanations: list[GroundedExplanation]  # only ones backed by guideline citations
    evidence: EvidenceSummary
    # Anything an agent could not do (LLM down, image analysis crashed, ...).
    # An assessment with warnings is shown but never cached.
    warnings: list[str] = []
    complete: bool
    generated_at: datetime
    # Which version of the pipeline made it: a stored assessment from an
    # older pipeline (e.g. Gemini text analysis) is never served from cache.
    pipeline_version: str = ""
    # Every photo looked at: kept or rejected (with the reason), its scene
    # and the photo model's boxes (drawn by the frontend).
    photos: list[PhotoAnalysis] = []
    # The LangGraph run: which agent did what, how long it took.
    trace: list[AgentStep] = []
    # Score below the threshold -> alternatives found automatically.
    recommendation: RecommendationOutcome | None = None


class AssessmentResponse(AssessmentReport):
    assessment_id: int
    cached: bool            # True when an earlier stored assessment was reused
    summary: str = ""       # one plain-language paragraph: why this score


class AssessRequest(BaseModel):
    query: str = Field(min_length=2, description='A place name, e.g. "Phoenix Marketcity Pune"')
    refresh: bool = Field(False, description="Collect fresh evidence and re-assess even if a stored assessment exists")


class PlaceSummary(BaseModel):
    """A stored place with the headline numbers of its latest assessment
    (all assessment fields are None when it has not been assessed yet)."""
    location_id: str
    name: str
    category: str
    latitude: float
    longitude: float
    address: str | None = None
    assessment_id: int | None = None
    overall_score: float | None = None
    confidence_score: float | None = None
    evidence_level: str | None = None
    complete: bool | None = None
    assessed_at: datetime | None = None
    verified_features: list[str] = []
    barrier_features: list[str] = []
    category_scores: list[CategoryScore] = []
    profiles: list[ProfileScore] = []       # the score for each mobility profile (filled from category_scores)

    @model_validator(mode="after")
    def _fill_profiles(self):
        if not self.profiles and self.category_scores:
            from app.agents.scoring import profile_scores
            self.profiles = profile_scores(self.category_scores)
        return self

    def score_for(self, profile: str | None) -> float | None:
        """overall_score for the default profile, else that profile's score."""
        if profile is None or self.overall_score is None:
            return self.overall_score
        return next((p.score for p in self.profiles if p.profile == profile), self.overall_score)


class Alternative(PlaceSummary):
    distance_km: float
    score_difference: float | None = None   # alternative minus target; None if the target is unassessed
    reasons: list[str] = []                 # why it is suggested, in plain words


class AlternativesResponse(BaseModel):
    target: PlaceSummary
    radius_km: float
    alternatives: list[Alternative]
    note: str | None = None                 # e.g. why the list is empty


class DiscoveryResponse(BaseModel):
    """What the Place Discovery agent did around a place, and the resulting
    recommendations (which now include the places it found and assessed)."""
    radius_km: float
    found: int                              # same-category places OpenStreetMap has within the radius
    source: str = ""                        # where they came from: "overpass" | "nominatim"
    stored_new: int                         # of those, newly stored
    assessed: list[str] = []                # names of places assessed just now
    assessed_places: list[PlaceSummary] = []  # their scores (better or not)
    failed: list[str] = []                  # "name: why" for assessments that failed
    alternatives: AlternativesResponse


RecommendationOutcome.model_rebuild()
AssessmentReport.model_rebuild()
AssessmentResponse.model_rebuild()
