"""Text Analysis agent — offline: the text model is replaced by a fake reader
(the real model is tested in test_text_model.py)."""

import pytest

from app.agents import text_analysis as ta
from app.agents.contracts import EvidenceSentence, OSMTag, TextAnalysisInput
from app.ml.text_model import SentenceFinding

SNIPPET = ("Accessibility features include wheelchair availability, ramps for entry and "
           "navigation, reserved parking for differently abled visitors.")


def tags(**kv):
    return [OSMTag(key=k.replace("__", ":"), value=v) for k, v in kv.items()]


class FakeReader:
    """Says what it is told about each sentence (by its text) and records the call."""

    def __init__(self, answers=None, fallback_reason=""):
        self.answers = answers or {}             # text -> {feature: (label, confidence)}
        self.calls = []
        self.fallback_reason = fallback_reason

    def read(self, place_name, category, sentences):
        self.calls.append((place_name, category, sentences))
        return [SentenceFinding(s["text"], s["source"], s.get("url", ""), 0.9,
                                {k: {"label": lab, "confidence": c} for k, (lab, c) in self.answers[s["text"]].items()})
                for s in sentences if s["text"] in self.answers]


def run(osm=None, snippets=None, sentences=None, reader=None):
    return ta.analyze_text(TextAnalysisInput(
        location_id="loc_t", location_name="Phoenix Marketcity", category="mall",
        osm_tags=osm or [], text_snippets=snippets or [], sentences=sentences or []), reader=reader)


def by_feature(output):
    return {(o.feature, o.status, o.source): o for o in output.observations}


# ── OSM layer ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value,expected", [
    ("yes",        {("accessible_entrance", "detected"), ("accessible_internal_movement", "detected")}),
    ("designated", {("accessible_entrance", "detected"), ("accessible_internal_movement", "detected")}),
    ("limited",    {("accessible_internal_movement", "detected")}),
    ("no",         {("accessible_entrance", "not_detected"), ("accessible_internal_movement", "not_detected")}),
    ("YES ",       {("accessible_entrance", "detected"), ("accessible_internal_movement", "detected")}),
    ("unknown",    set()),
])
def test_wheelchair_tag_rules(value, expected):
    out = ta.observations_from_osm([OSMTag(key="wheelchair", value=value)])
    assert {(o.feature, o.status) for o in out} == expected
    assert all(o.source == "osm" and o.evidence == f"wheelchair={value}" for o in out)


@pytest.mark.parametrize("key,value,feature,status", [
    ("toilets:wheelchair", "yes", "accessible_toilet_sign", "detected"),
    ("toilets:wheelchair", "no", "accessible_toilet_sign", "not_detected"),
    ("ramp", "yes", "ramp", "detected"),
    ("ramp:wheelchair", "no", "ramp", "not_detected"),
    ("handrail", "yes", "handrail", "detected"),
    ("automatic_door", "button", "accessible_internal_movement", "detected"),
])
def test_other_tag_rules(key, value, feature, status):
    (obs,) = ta.observations_from_osm([OSMTag(key=key, value=value)])
    assert (obs.feature, obs.status) == (feature, status)


def test_unscored_or_unclear_tags_produce_nothing():
    out = ta.observations_from_osm(tags(door__width="0.9", step_count="3", kerb="lowered",
                                        entrance="main", tactile_paving="yes", ramp="maybe",
                                        automatic_door="no"))
    assert out == []


def test_no_text_means_no_observations_and_no_model_call():
    reader = FakeReader()
    out = run(reader=reader)
    assert out.observations == [] and out.warnings == [] and reader.calls == []
    assert run(snippets=["   ", "", "too short"], reader=reader).observations == [] and reader.calls == []


def test_findings_become_observations_with_the_sentence_and_its_page():
    page = EvidenceSentence(text="Lifts and ramps at every entrance of the mall.", source="result page",
                            url="https://p.example/mall", context="Facilities")
    reader = FakeReader({page.text: {"lift_or_elevator_sign": ("present", 0.97), "stairs": ("absent", 0.8)}})
    out = run(sentences=[page], reader=reader)
    got = {(o.feature, o.status): o for o in out.observations}
    assert set(got) == {("lift_or_elevator_sign", "detected"), ("stairs", "not_detected")}
    lift = got[("lift_or_elevator_sign", "detected")]
    assert (lift.source, lift.confidence, lift.evidence, lift.source_url) == ("text", 0.97, page.text, "https://p.example/mall")
    assert reader.calls[0][:2] == ("Phoenix Marketcity", "mall") and out.sentences_read == 1


def test_snippets_are_read_as_search_snippets_without_a_url():
    reader = FakeReader({SNIPPET: {"ramp": ("present", 0.9)}})
    (o,) = run(snippets=[SNIPPET], reader=reader).observations
    assert o.source_url is None and reader.calls[0][2][0]["source"] == "search snippet"


def test_weak_findings_are_dropped():
    reader = FakeReader({SNIPPET: {"ramp": ("present", 0.2), "lift_or_elevator_sign": ("present", 0.5)}})
    assert [o.feature for o in run(snippets=[SNIPPET], reader=reader).observations] == ["lift_or_elevator_sign"]


def test_sentences_are_cleaned_deduplicated_and_accessibility_text_goes_first(monkeypatch):
    monkeypatch.setattr(ta, "MAX_SENTENCES", 2)
    plain = EvidenceSentence(text="Opening offers on all fashion brands this week.", source="official website")
    access = EvidenceSentence(text="The  mall has a   ramp near gate 2.", source="official website")
    dup = EvidenceSentence(text="the mall has a ramp near GATE 2.", source="result page")
    other = EvidenceSentence(text="Lifts are next to the food court.", source="result page")
    reader = FakeReader()
    run(sentences=[plain, access, dup, other], reader=reader)
    assert [s["text"] for s in reader.calls[0][2]] == ["The mall has a ramp near gate 2.", "Lifts are next to the food court."]


def test_a_few_quotes_per_claim_are_kept_most_confident_first(monkeypatch):
    monkeypatch.setattr(ta, "MAX_QUOTES_PER_CLAIM", 2)
    texts = [f"Ramp number {i} at the entrance of the mall." for i in range(4)]
    reader = FakeReader({t: {"ramp": ("present", 0.5 + i / 10)} for i, t in enumerate(texts)})
    out = run(sentences=[EvidenceSentence(text=t, source="result page") for t in texts], reader=reader)
    assert [o.evidence for o in out.observations] == [texts[3], texts[2]]


def test_contradictions_are_kept_for_the_scorer():
    yes, no = "The mall has lifts to every floor.", "There are no lifts in the old wing of the mall."
    reader = FakeReader({yes: {"lift_or_elevator_sign": ("present", 0.9)}, no: {"lift_or_elevator_sign": ("absent", 0.8)}})
    out = run(snippets=[yes, no], reader=reader)
    assert {o.status for o in out.observations} == {"detected", "not_detected"}


def test_osm_and_text_agreeing_are_both_reported():
    reader = FakeReader({SNIPPET: {"ramp": ("present", 0.9)}})
    out = run(osm=tags(ramp="yes"), snippets=[SNIPPET], reader=reader)
    assert {o.source for o in out.observations} == {"osm", "text"}


def test_the_keyword_fallback_is_used_and_reported_when_no_model_is_trained(monkeypatch, tmp_path):
    from app.ml import text_model
    monkeypatch.setattr(ta, "_reader", None)
    monkeypatch.setattr(text_model.TextAccessModel.__init__, "__defaults__", (tmp_path, None))   # no model there
    out = run(snippets=["Phoenix Marketcity has no lifts for visitors."])
    assert "keyword rules were used instead" in out.warnings[0]
    assert [(o.feature, o.status) for o in out.observations] == [("lift_or_elevator_sign", "not_detected")]
    monkeypatch.setattr(ta, "_reader", None)


def test_output_order_is_stable():
    reader = FakeReader({SNIPPET: {"accessible_parking_sign": ("present", 0.9), "ramp": ("present", 0.9)}})
    out = run(osm=tags(wheelchair="yes"), snippets=[SNIPPET], reader=reader)
    order = list(ta.FEATURES)
    keys = [order.index(o.feature) for o in out.observations]
    assert keys == sorted(keys)


def test_a_review_sites_poll_options_are_not_read_as_an_answer():
    poll = ("COEP Technological University - Review — Definitely, it's clean and easily accessible! Is it easily "
            "accessible with a wheelchair? No So-so. Definitely! Is the place air conditioned? No Only a small ...")
    answer = "Is it wheelchair accessible? Yes, no steps at the entrance and a lift inside."
    attributes = "Accessibility. Wheelchair-accessible entrance; Wheelchair-accessible car park."
    chosen = [s["text"] for s in ta.select_sentences(TextAnalysisInput(
        location_id="l", location_name="COEP", category="college", osm_tags=[],
        text_snippets=[poll, answer, attributes], sentences=[]))]
    assert chosen == [answer, attributes]
