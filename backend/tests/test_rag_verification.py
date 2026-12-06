"""RAG Verification agent with the corpus and Gemini replaced by fakes."""

import pytest

from app.agents import rag_verification as rag
from app.agents.contracts import Claim, RAGVerificationInput
from app.llm_client import LLMError
from tests.test_guidelines import index


class Fakes:
    def __init__(self, monkeypatch):
        self.answer = {"explanations": []}
        self.prompts = []
        self.index = index()
        monkeypatch.setattr(rag, "get_index", lambda: self.index)
        monkeypatch.setattr(rag, "generate_json", self._generate)

    def _generate(self, prompt, **kw):
        self.prompts.append(prompt)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def fakes(monkeypatch):
    return Fakes(monkeypatch)


def verify(*claims, category="mall"):
    return rag.verify_against_guidelines(RAGVerificationInput(
        location_id="loc_1", category=category,
        claims=[Claim(feature=f, status=s, confidence=None) for f, s in claims]))


def expl(feature, text, *cites):
    return {"feature": feature, "explanation": text, "cites": list(cites)}


def test_grounded_explanation_is_kept_with_its_citation(fakes):
    fakes.answer = {"explanations": [expl("ramp", "A ramp was found; the guideline asks for a gradient of 1:12 - check on site.", "3.10.1")]}
    out = verify(("ramp", "detected"))
    (e,) = out.explanations
    assert e.feature == "ramp" and e.citations[0].clause == "3.10.1"
    assert "p.104" in e.citations[0].source and "Harmonised Guidelines" in e.citations[0].source
    assert e.citations[0].text_excerpt.startswith("Ramps shall have")


def test_prompt_shows_each_feature_its_own_clauses_and_status(fakes):
    verify(("ramp", "detected"), ("handrail", "not_verified"), ("accessible_toilet_sign", "not_detected"))
    p = fakes.prompts[0]
    assert "FEATURE ramp (Ramp) - PRESENT" in p and "FEATURE handrail (Handrails) - NOT VERIFIED" in p
    assert "FEATURE accessible_toilet_sign (Accessible restroom) - ABSENT" in p
    assert "[3.10.1]" in p and "[3.11.1]" in p and "[4.9.1]" in p and "mall" in p


def test_citations_must_come_from_that_features_own_clauses(fakes):
    fakes.answer = {"explanations": [
        expl("ramp", "Toilets need grab bars.", "4.9.1"),                 # shown, but for another feature
        expl("handrail", "Handrails are needed on stairs.", "3.11.1", "99.9"),  # one invented id: removed
    ]}
    out = verify(("ramp", "detected"), ("handrail", "detected"), ("accessible_toilet_sign", "detected"))
    assert [e.feature for e in out.explanations] == ["handrail"]
    assert [c.clause for c in out.explanations[0].citations] == ["3.11.1"]


def test_invented_numbers_drop_the_explanation(fakes):
    fakes.answer = {"explanations": [
        expl("ramp", "Ramps need a gradient of 1:20.", "3.10.1"),
        expl("handrail", "Handrails go at 760-900 mm, see 3.11.1.", "3.11.1"),
    ]}
    out = verify(("ramp", "detected"), ("handrail", "detected"))
    assert [e.feature for e in out.explanations] == ["handrail"]


def test_a_number_is_grounded_by_any_cited_clause_and_ratio_parts(fakes):
    fakes.answer = {"explanations": [expl("ramp", "Gradient 1 in 12, landings of 1500 mm.", "3.10.1", "3.10.2")]}
    assert len(verify(("ramp", "detected")).explanations) == 1


def test_numbers_only_in_uncited_clauses_do_not_count(fakes):
    fakes.answer = {"explanations": [expl("ramp", "Landings of 1500 mm.", "3.10.1")]}
    assert verify(("ramp", "detected")).explanations == []


@pytest.mark.parametrize("item", [
    expl("ramp", "", "3.10.1"), expl("ramp", "text"), {"feature": "ramp", "explanation": "x", "cites": "3.10.1"},
    expl("warp_drive", "x", "3.10.1"), expl("stairs", "not asked about", "3.10.1"), "ramp",
])
def test_unusable_items_are_dropped(fakes, item):
    fakes.answer = {"explanations": [item]}
    assert verify(("ramp", "detected")).explanations == []


def test_one_explanation_per_feature_in_claim_order(fakes):
    fakes.answer = {"explanations": [
        expl("handrail", "Handrails matter.", "3.11.1"),
        expl("ramp", "first", "3.10.1"), expl("ramp", "second", "3.10.1"),
    ]}
    out = verify(("ramp", "detected"), ("handrail", "detected"))
    assert [(e.feature, e.explanation) for e in out.explanations] == [("ramp", "first"), ("handrail", "Handrails matter.")]


def test_long_explanations_are_clipped(fakes):
    fakes.answer = {"explanations": [expl("ramp", "word " * 200, "3.10.1")]}
    assert len(verify(("ramp", "detected")).explanations[0].explanation) <= rag.MAX_EXPLANATION_CHARS


@pytest.mark.parametrize("answer", [[], "x", {"explanations": "x"}, {}])
def test_garbage_answers_are_errors(fakes, answer):
    fakes.answer = answer
    with pytest.raises(rag.RAGError):
        verify(("ramp", "detected"))


def test_model_failure_is_an_error(fakes):
    fakes.answer = LLMError("quota")
    with pytest.raises(rag.RAGError, match="explanation model failed"):
        verify(("ramp", "detected"))


def test_missing_corpus_is_an_error(monkeypatch):
    def missing():
        raise rag.CorpusMissing("not built")
    monkeypatch.setattr(rag, "get_index", missing)
    with pytest.raises(rag.RAGError, match="not built"):
        verify(("ramp", "detected"))


def test_unknown_and_duplicate_claims_are_ignored_and_nothing_to_ask_means_no_call(fakes):
    assert verify(("warp_drive", "detected")).explanations == [] and fakes.prompts == []
    verify(("ramp", "detected"), ("ramp", "not_detected"))
    assert fakes.prompts[0].count("FEATURE ramp") == 1 and "PRESENT" in fakes.prompts[0]


def test_orchestrator_keeps_these_explanations(fakes, monkeypatch):
    from app.agents.contracts import LocationResolutionOutput, OSMTag, TextAnalysisOutput
    from app.services import assessment as svc
    monkeypatch.setattr(svc, "analyze_text", lambda inp: TextAnalysisOutput(
        location_id=inp.location_id, observations=svc.observations_from_osm(inp.osm_tags)))
    fakes.answer = {"explanations": [expl("accessible_entrance", "x", "99.9"), expl("ramp", "Ramp rules.", "3.10.1")]}
    loc = LocationResolutionOutput(location_id="loc_1", name="M", category="mall", latitude=18.5, longitude=73.8,
                                   address="Pune", osm_ref="W1")
    r = svc.run_pipeline(loc, [OSMTag(key="ramp", value="yes")], [], [])
    assert r.complete and [e.feature for e in r.explanations] == ["ramp"]
