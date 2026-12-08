"""RAG Verification agent (no LLM): retrieval + verbatim requirement + template."""

import re

import pytest

from app.agents import rag_verification as rag
from app.agents.contracts import Claim, RAGVerificationInput
from app.features import FEATURES
from tests.test_guidelines import FakeReranker, hybrid, index


def verify(*claims, category="mall", retriever=None):
    return rag.verify_against_guidelines(RAGVerificationInput(
        location_id="loc_1", category=category,
        claims=[Claim(feature=f, status=s, confidence=None) for f, s in claims]), retriever=retriever or hybrid())


def test_an_explanation_quotes_the_guideline_verbatim_and_cites_it():
    (e,) = verify(("ramp", "detected")).explanations
    quote = re.search(r"“(.+)”", e.explanation).group(1)
    clause = next(c for c in index().clauses if c.id == e.citations[0].clause)
    assert quote in " ".join(clause.text.split())
    assert e.explanation.startswith("Our evidence indicates this place has a ramp.")
    assert f"(clause {clause.id})" in e.explanation and "checked on site" in e.explanation


def test_every_number_in_an_explanation_is_the_guidelines_own():
    out = verify(*[(f, s) for f in FEATURES for s in ("detected",)])
    for e in out.explanations:
        cited = " ".join(c.text_excerpt for c in e.citations) + " " + " ".join(
            cl.text for cl in index().clauses if cl.id in {c.clause for c in e.citations})
        for n in re.findall(r"\d+(?:[.:]\d+)*", e.explanation.split("says:")[1]):
            assert n in cited, (e.feature, n)


@pytest.mark.parametrize("feature, status, start", [
    ("ramp", "not_detected", "Our evidence indicates this place lacks a ramp."),
    ("ramp", "not_verified", "We found no reliable evidence about a ramp here."),
    ("stairs", "detected", "Our evidence reports steps or stairs on the way in at this place, a barrier"),
    ("stairs", "not_detected", "Our evidence reports no steps or stairs on the way in here."),
    ("accessible_toilet_sign", "detected", "Our evidence indicates this place has an accessible restroom."),
])
def test_templates_follow_status_and_polarity(feature, status, start):
    assert rag.evidence_sentence(feature, status).startswith(start)


def test_barriers_ask_for_an_alternative_and_absence_explains_why_it_matters():
    assert "step-free alternative" in rag.check_sentence("stairs", "detected")
    assert "absence matters" in rag.check_sentence("ramp", "not_detected")
    assert "never" not in rag.check_sentence("ramp", "detected")


def test_no_explanation_ever_claims_compliance():
    for f in FEATURES:
        for s in ("detected", "not_detected", "not_verified"):
            text = rag.evidence_sentence(f, s) + " " + rag.check_sentence(f, s)
            assert not re.search(r"\b(complies|compliant|meets the|conforms)\b", text, re.I)


def test_one_explanation_per_feature_in_claim_order_and_unknown_ignored():
    out = verify(("handrail", "detected"), ("warp_drive", "detected"), ("ramp", "detected"), ("ramp", "not_detected"))
    assert [e.feature for e in out.explanations] == ["handrail", "ramp"]
    assert out.explanations[1].explanation.startswith("Our evidence indicates this place has a ramp.")


def test_the_reranker_picks_the_quoted_sentence():
    rr = FakeReranker("landing")
    (e,) = verify(("ramp", "detected"), retriever=hybrid(rr)).explanations
    assert "landing of 1500 mm" in e.explanation


def test_missing_corpus_is_an_error(monkeypatch):
    def missing():
        raise rag.CorpusMissing("not built")
    monkeypatch.setattr(rag, "get_index", missing)
    monkeypatch.setattr(rag, "_retriever", None)
    with pytest.raises(rag.RAGError, match="not built"):
        rag.verify_against_guidelines(RAGVerificationInput(location_id="l", category="mall",
                                                           claims=[Claim(feature="ramp", status="detected")]))


def test_without_models_retrieval_falls_back_to_bm25(monkeypatch):
    import app.ml.embeddings as emb
    monkeypatch.setattr(rag, "get_index", index)
    monkeypatch.setattr(emb, "get_embedder", lambda: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setattr(emb, "get_reranker", lambda: (_ for _ in ()).throw(OSError("offline")))
    r = rag.build_retriever()
    assert r.method == "BM25" and r.for_feature("ramp")


def test_without_the_pgvector_table_vectors_are_kept_in_memory(monkeypatch):
    import app.agents.guideline_store as gs
    import app.ml.embeddings as emb
    from tests.test_guidelines import FakeEmbedder
    monkeypatch.setattr(rag, "get_index", index)
    monkeypatch.setattr(emb, "get_embedder", FakeEmbedder)
    monkeypatch.setattr(emb, "get_reranker", lambda: FakeReranker("x"))
    monkeypatch.setattr(gs, "PgVectorStore", lambda engine: (_ for _ in ()).throw(LookupError("empty")))
    r = rag.build_retriever()
    assert r.method == "BM25 + MiniLM embeddings (in-memory vectors) + cross-encoder re-ranking"


def test_the_real_corpus_gives_a_grounded_explanation_for_every_feature():
    from app.agents.guidelines import HybridRetriever, get_index
    out = verify(*[(f, "not_verified") for f in FEATURES], retriever=HybridRetriever(get_index()))
    assert {e.feature for e in out.explanations} == set(FEATURES)
    for e in out.explanations:
        assert e.citations and "Harmonised Guidelines" in e.citations[0].source


def test_orchestrator_keeps_these_explanations(monkeypatch):
    from app.agents.contracts import LocationResolutionOutput, OSMTag, TextAnalysisOutput
    from app.services import assessment as svc
    monkeypatch.setattr(svc, "analyze_text", lambda inp: TextAnalysisOutput(
        location_id=inp.location_id, observations=svc.observations_from_osm(inp.osm_tags)))
    monkeypatch.setattr(rag, "_retriever", hybrid())
    loc = LocationResolutionOutput(location_id="loc_1", name="M", category="mall", latitude=18.5, longitude=73.8,
                                   address="Pune", osm_ref="W1")
    r = svc.run_pipeline(loc, [OSMTag(key="ramp", value="yes")], [], [])
    assert r.complete and "ramp" in [e.feature for e in r.explanations]
