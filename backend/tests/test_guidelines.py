"""Guideline retrieval (BM25 + section routing) on a small hand-made corpus."""

import json

import pytest

from app.agents import guidelines as g
from app.features import FEATURES

CORPUS = [
    {"id": "3.10.1", "section": "3.10", "title": "External Ramps", "page": 104,
     "text": "Ramps shall have a gradient not steeper than 1:12 and a clear width of 1200 mm with handrails on both sides."},
    {"id": "3.10.2", "section": "3.10", "title": "External Ramps", "page": 105,
     "text": "A landing of 1500 mm shall be provided at every 9 m of ramp run."},
    {"id": "4.6.1", "section": "4.6", "title": "Internal Ramps", "page": 168,
     "text": "Internal ramps follow the same gradient as external ramps."},
    {"id": "4.9.1", "section": "4.9", "title": "Internal Sanitary Provisions", "page": 188,
     "text": "At least one unisex accessible toilet with grab bars shall be provided; a ramp may lead to it."},
    {"id": "3.11.1", "section": "3.11", "title": "Handrails and Grab Bars", "page": 105,
     "text": "Handrails shall be at a height of 760-900 mm."},
]


def index(rows=CORPUS):
    return g.GuidelineIndex([g.Clause(id=r["id"], section=r["section"], title=r["title"], page=r["page"], text=r["text"])
                             for r in rows])


def test_every_feature_has_sections_and_a_query():
    assert set(g.FEATURE_SECTIONS) == set(FEATURES) == set(g.FEATURE_QUERIES)


def test_tokenizer_lowercases_drops_stopwords_and_plural_s():
    assert g.tokenize("The Ramps shall have Handrails, glass and bus") == ["ramp", "handrail", "glass", "bus"]


def test_routing_keeps_ramp_questions_in_ramp_sections():
    hits = index().for_feature("ramp", k=5)
    assert {c.section for c in hits} <= {"3.10", "4.6", "3.7"}
    assert "4.9.1" not in [c.id for c in hits]          # mentions "ramp" but is the toilet chapter


def test_best_matching_clause_comes_first():
    hits = index().for_feature("ramp", k=3)
    assert hits[0].id == "3.10.1"
    assert len(hits) == 3


def test_k_limits_results_and_zero_scores_are_not_returned():
    idx = index()
    assert len(idx.for_feature("ramp", k=1)) == 1
    assert idx.search("elevator", k=3) == []


def test_falls_back_to_the_whole_corpus_when_routing_finds_nothing():
    rows = [dict(r, section="9.9", id="9.9." + r["id"]) for r in CORPUS]
    hits = index(rows).for_feature("handrail", k=1)
    assert hits and "Handrail" in hits[0].text


def clause(id_):
    return g.Clause(id=id_, section="", title="", page=1, text="x")


def test_section_match_by_id_prefix_not_substring():
    assert not clause("3.100.1").in_sections(("3.10",))
    assert clause("3.10.4").in_sections(("3.10",))
    assert clause("3.10").in_sections(("3.10",))
    assert not clause("3.1").in_sections(("3.10",))


def test_clause_parts_and_renumbered_duplicates_belong_to_their_clause():
    assert clause("4.9.2#3").in_sections(("4.9.2",))
    assert clause("3.10.6b").in_sections(("3.10.6",))
    assert clause("3.10.6b#2").in_sections(("3.10",))
    assert not clause("4.9.20").in_sections(("4.9.2",))
    assert clause("4.9.2#3").base_id == "4.9.2"


def test_bm25_prefers_rarer_terms_and_saturates():
    bm = g.BM25([["ramp", "ramp", "ramp"], ["ramp", "toilet"], ["door"]])
    assert bm.score(["toilet"], 1) > bm.score(["ramp"], 1)          # toilet is rarer
    assert bm.score(["ramp"], 0) < 3 * bm.score(["ramp"], 1)          # tf saturates


def test_corpus_loading(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(CORPUS + [{"id": "x", "text": ""}]), encoding="utf-8")
    clauses = g.load_clauses(p)
    assert len(clauses) == len(CORPUS) and clauses[0].page == 104
    with pytest.raises(g.CorpusMissing):
        g.load_clauses(tmp_path / "missing.json")
    (tmp_path / "e.json").write_text("[]", encoding="utf-8")
    with pytest.raises(g.CorpusMissing):
        g.load_clauses(tmp_path / "e.json")


# ── the real corpus shipped in data/guidelines (built from the PDF) ─────

real = pytest.mark.skipif(not g.CORPUS_PATH.exists(), reason="guideline corpus not built")


@real
def test_real_corpus_is_well_formed():
    clauses = g.load_clauses()
    assert len(clauses) > 200
    assert len({c.id for c in clauses}) == len(clauses)
    assert all(c.section and c.title and len(c.text) >= 60 for c in clauses)


@real
def test_every_feature_retrieves_clauses_from_its_own_sections():
    idx = g.GuidelineIndex(g.load_clauses())
    for feature, sections in g.FEATURE_SECTIONS.items():
        hits = idx.search(f"{g.FEATURE_QUERIES[feature]}", 3, sections)
        assert hits, feature
        assert all(h.in_sections(sections) for h in hits), feature


@real
def test_known_requirements_are_retrievable():
    idx = g.GuidelineIndex(g.load_clauses())
    ramp = " ".join(c.text for c in idx.for_feature("ramp", k=3))
    assert "1:12" in ramp
    handrail = " ".join(c.text for c in idx.for_feature("handrail", k=3))
    assert "900" in handrail
