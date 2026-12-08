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


# ── hybrid retrieval (Step 4) ─────────────────────────────────────────────

class FakeEmbedder:
    """Bag-of-concepts vectors: enough to tell meaning from wording in tests."""
    CONCEPTS = [("ramp", "slope", "gradient"), ("toilet", "wc", "restroom"), ("handrail", "grab", "rail")]

    def encode(self, texts):
        out = []
        for t in texts:
            t = t.lower()
            v = [float(any(w in t for w in words)) for words in self.CONCEPTS]
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / norm for x in v])
        return out


class FakeReranker:
    def __init__(self, favourite):
        self.favourite = favourite
        self.calls = 0

    def score(self, query, passages):
        self.calls += 1
        return [1.0 if self.favourite in p else 0.0 for p in passages]


def hybrid(reranker=None):
    idx = index()
    emb = FakeEmbedder()
    store = g.MemoryVectorStore([c.id for c in idx.clauses], emb.encode([g.clause_text(c) for c in idx.clauses]))
    return g.HybridRetriever(idx, embedder=emb, store=store, reranker=reranker)


def test_rrf_rewards_agreement_and_ignores_score_scales():
    assert g.rrf(["a", "b", "c"], ["c", "a"]) == ["a", "c", "b"]
    assert g.rrf(["x"]) == ["x"] and g.rrf() == []


def test_dense_retrieval_finds_meaning_without_shared_words():
    r = hybrid()
    hits = r.ranked("slope for wheelchairs", None, 2, use_bm25=False)   # no clause says "slope"
    assert {c.id for c in hits} <= {"3.10.1", "3.10.2", "4.6.1", "4.9.1"} and hits[0].id in {"3.10.1", "4.6.1", "3.10.2"}
    assert r.ranked("slope for wheelchairs", None, 2, use_dense=False) == []          # BM25 alone finds nothing


def test_routing_still_applies_to_dense_hits():
    hits = hybrid().ranked("toilet grab bars", ("3.10",), 3)
    assert hits and all(c.section == "3.10" for c in hits)


def test_the_reranker_has_the_last_word():
    rr = FakeReranker("landing")
    hits = hybrid(rr).for_feature("ramp", k=2)
    assert hits[0].id == "3.10.2" and rr.calls == 1


def test_method_names_every_stage_used():
    assert hybrid(FakeReranker("x")).method == "BM25 + MiniLM embeddings (in-memory vectors) + cross-encoder re-ranking"
    assert g.HybridRetriever(index()).method == "BM25"


def test_requirement_sentences_are_verbatim_and_prefer_requirements():
    c = g.Clause(id="9.1", section="9", title="Ramps", page=1,
                 text="Ramps are useful for many people. Ramps shall not be steeper than 1:12 for wheelchair users. "
                      "See Table 3 for other values of ramp length.")
    (sentence, clause), = g.requirement_sentences("ramp gradient wheelchair", [c])
    assert sentence == "Ramps shall not be steeper than 1:12 for wheelchair users." and clause is c
    assert sentence in c.text


def test_pgvector_store_orders_by_cosine_distance(db):
    from sqlalchemy import text
    from app.agents.guideline_store import PgVectorStore
    from app.ml.embeddings import EMBEDDING_MODEL
    conn = db.connection()
    conn.execute(text("DELETE FROM guideline_clauses"))
    rows = {"a": [1.0, 0.0], "b": [0.6, 0.8], "c": [0.0, 1.0]}
    for cid, v in rows.items():
        vec = "[" + ",".join(str(x) for x in v + [0.0] * 382) + "]"
        conn.execute(text("INSERT INTO guideline_clauses (id, section, title, page, text, embedding, model) "
                          "VALUES (:id, 's', 't', 1, 'x', CAST(:v AS vector), :m)"), {"id": cid, "v": vec, "m": EMBEDDING_MODEL})

    class Engine:                                    # the store's queries run inside this test's transaction
        def connect(self):
            import contextlib
            return contextlib.nullcontext(conn)

    store = PgVectorStore(Engine())
    q = [1.0, 0.1] + [0.0] * 382
    assert store.count == 3 and store.nearest(q, None, 3) == ["a", "b", "c"]
    assert store.nearest(q, ["c", "b"], 1) == ["b"]


def test_an_empty_pgvector_table_is_reported(db):
    from sqlalchemy import text
    from app.agents.guideline_store import PgVectorStore
    conn = db.connection()
    conn.execute(text("DELETE FROM guideline_clauses"))

    class Engine:
        def connect(self):
            import contextlib
            return contextlib.nullcontext(conn)

    with pytest.raises(LookupError, match="build_guideline_index"):
        PgVectorStore(Engine())


def test_a_confident_model_cannot_pick_figure_labels_or_childrens_sizes():
    c = g.Clause(id="9.2", section="9", title="Toilets", page=1,
                 text="Male section shall have at least one urinal for children at a lower height. "
                      "Ramps it shall Warning Tiles Landing Up Landing be considered gentle. "
                      "The accessible toilet shall have a clear turning space of 1500 mm for a wheelchair.")

    class LovesJunk:
        def score(self, query, passages):
            return [100.0 if ("urinal" in p or "Warning" in p) else -5.0 for p in passages]

    (sentence, _), = g.requirement_sentences("accessible toilet wheelchair", [c], LovesJunk())
    assert sentence.startswith("The accessible toilet shall have a clear turning space")
