"""
"What to fix": an owner's improvement plan, computed from the assessment.

For every feature that is missing, a barrier, contradictory or simply not
known, the plan says what to do, quotes the guideline's requirement (the
RAG agent's verbatim clause), and shows how much the score would rise if it
were fixed. The gain is not guessed: the place is re-scored by the same
scoring agent with one extra observation ("fixed, confirmed on a visit"),
for the chosen mobility profile. Nothing here calls the web or a model.
"""

from pydantic import BaseModel

from app.agents.contracts import Observation, ScoringInput
from app.agents.scoring import profile_score, score_location
from app.features import DEFAULT_PROFILE, DETECTED, FEATURES, NOT_DETECTED, PROFILES

# What an owner can do about each feature (the guideline quote gives the numbers).
ACTIONS = {
    "accessible_entrance": "Make the main entrance step-free: level, or with a ramp, and a wide enough door.",
    "stairs": "Give the steps a step-free alternative (a ramp or a lift) and handrails on both sides.",
    "ramp": "Build a ramp at the entrance and between levels, gentle enough to climb in a wheelchair.",
    "lift_or_elevator_sign": "Provide a passenger lift to every floor used by visitors, with accessible controls.",
    "handrail": "Fit handrails on both sides of every ramp and staircase.",
    "accessible_toilet_sign": "Provide at least one wheelchair-accessible toilet with grab bars and turning space.",
    "accessible_parking_sign": "Reserve accessible parking bays (or a drop-off point) close to the entrance.",
    "pathway_obstruction": "Keep the walking routes clear: remove clutter and repair broken or uneven surfaces.",
    "accessible_internal_movement": "Keep circulation inside step-free, with wide doors and corridors.",
    "accessible_seating": "Provide seating and a lowered service counter usable from a wheelchair.",
}
assert set(ACTIONS) == set(FEATURES)

PROBLEMS = {"barrier": "Barrier present", "missing": "Missing", "unclear": "Sources disagree",
            "unknown": "Not known: check on site"}
FIXED_CONFIDENCE = 0.9


class Fix(BaseModel):
    feature: str
    label: str
    problem: str                 # barrier | missing | unclear | unknown
    problem_label: str
    action: str
    gain: float                  # score points gained (for the profile) if this is fixed
    requirement: dict | None = None   # {"clause", "quote", "source"} from the guidelines


class FixPlan(BaseModel):
    location_id: str
    profile: str
    profile_label: str
    current_score: float
    potential_score: float       # every fix below applied
    fixes: list[Fix]


def _fixed(feature: str) -> Observation:
    f = FEATURES[feature]
    return Observation(feature=feature, status=NOT_DETECTED if f.polarity == "barrier" else DETECTED,
                       confidence=FIXED_CONFIDENCE, source="user", evidence="(what if) fixed and confirmed on a visit")


def _score(location_id: str, observations: list[Observation], profile: str) -> float:
    out = score_location(ScoringInput(location_id=location_id, category="", observations=observations))
    return profile_score(out.category_scores, profile).score


def improvement_plan(report, profile: str | None = None, requirement=None) -> FixPlan:
    """report: an AssessmentReport. requirement(feature, category) -> quote dict
    (default: the RAG agent's; any failure just leaves the quote out)."""
    profile = profile or DEFAULT_PROFILE
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}")
    if requirement is None:
        from app.agents.rag_verification import requirement
    loc = report.location
    observations = list(report.observations)
    current = _score(loc.location_id, observations, profile)

    fixes = []
    for a in report.scoring.features:
        f = FEATURES.get(a.feature)
        if f is None:
            continue
        if a.status == "uncertain":
            problem = "unclear"
        elif a.status == "not_verified":
            problem = "unknown"
        elif f.polarity == "barrier":
            problem = "barrier" if a.status == DETECTED else None
        else:
            problem = "missing" if a.status == NOT_DETECTED else None
        if problem is None:
            continue
        gain = round(_score(loc.location_id, observations + [_fixed(a.feature)], profile) - current, 1)
        try:
            quote = requirement(a.feature, loc.category)
        except Exception:
            quote = None
        fixes.append(Fix(feature=a.feature, label=f.label, problem=problem, problem_label=PROBLEMS[problem],
                         action=ACTIONS[a.feature], gain=max(gain, 0.0), requirement=quote))

    order = {"barrier": 0, "missing": 0, "unclear": 1, "unknown": 2}
    fixes.sort(key=lambda x: (order[x.problem], -x.gain, x.label))
    potential = _score(loc.location_id, observations + [_fixed(x.feature) for x in fixes], profile)
    return FixPlan(location_id=loc.location_id, profile=profile, profile_label=PROFILES[profile].label,
                   current_score=round(current, 1), potential_score=round(potential, 1), fixes=fixes)
