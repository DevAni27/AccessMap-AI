"""
Build the RAG index (Step 4): embed every guideline clause with MiniLM and
store it in Postgres (pgvector), then measure retrieval quality.

    python scripts/create_tables.py            # once: enables pgvector, creates guideline_clauses
    python scripts/build_guideline_index.py    # embeds 294 clauses (~1 min first time: model download)
    python scripts/build_guideline_index.py --eval-only

Evaluation (honest, no hand-made answers needed): 30 natural questions,
3 per feature ("can a wheelchair user get in without steps?"). A retrieved
clause is RELEVANT if it belongs to the guideline sections that govern that
feature (the document's own table of contents, guidelines.FEATURE_SECTIONS).
Retrieval runs over the WHOLE corpus (no section routing), so the methods
must find the right chapter themselves. Reported: precision@3 and MRR for
  BM25 alone | embeddings alone (pgvector) | hybrid (RRF) | hybrid + cross-encoder.
Written to data/guidelines/retrieval_eval.md.
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents.guidelines import FEATURE_SECTIONS, HybridRetriever, clause_text, get_index

OUT = Path(__file__).resolve().parents[1] / "data" / "guidelines" / "retrieval_eval.md"

QUESTIONS = {
    "accessible_entrance": ["can a wheelchair user enter the building without steps",
                            "how wide must the accessible entrance door be",
                            "level approach to the main entrance of a building"],
    "stairs": ["requirements for steps and staircases", "height of risers and depth of treads",
               "stair nosing and colour contrast on step edges"],
    "ramp": ["maximum slope of a wheelchair ramp", "how wide should a ramp be",
             "landings at the top and bottom of a ramp"],
    "lift_or_elevator_sign": ["minimum size of a lift car for a wheelchair", "lift door clear opening width",
                              "height of lift call buttons and controls"],
    "handrail": ["height of handrails on both sides", "grab bar diameter and grip",
                 "handrail extension at the end of stairs"],
    "accessible_toilet_sign": ["accessible toilet for wheelchair users", "grab bars next to the water closet",
                               "turning space inside a toilet"],
    "accessible_parking_sign": ["reserved car parking for disabled people", "size of an accessible parking bay",
                                "parking signage with the wheelchair symbol"],
    "pathway_obstruction": ["obstacles on the walkway", "clear width of an access route",
                            "gratings and manholes on paths"],
    "accessible_internal_movement": ["corridor width for wheelchair users", "internal door clear width",
                                     "turning space in corridors"],
    "accessible_seating": ["space for a wheelchair in a waiting area", "height of service counters",
                           "seating for persons with disabilities"],
}


def build() -> int:
    from sqlalchemy import text
    from app.database import engine
    from app.ml.embeddings import DIMENSIONS, EMBEDDING_MODEL, get_embedder
    index = get_index()
    t0 = time.time()
    embedder = get_embedder()
    vectors = embedder.encode([clause_text(c) for c in index.clauses])
    assert all(len(v) == DIMENSIONS for v in vectors)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM guideline_clauses"))
        conn.execute(text("INSERT INTO guideline_clauses (id, section, title, page, text, embedding, model) "
                          "VALUES (:id, :section, :title, :page, :text, CAST(:embedding AS vector), :model)"),
                     [{"id": c.id, "section": c.section, "title": c.title, "page": c.page, "text": c.text,
                       "embedding": "[" + ",".join(f"{x:.6f}" for x in v) + "]", "model": EMBEDDING_MODEL}
                      for c, v in zip(index.clauses, vectors)])
    print(f"stored {len(vectors)} clause embeddings ({DIMENSIONS}-d, {EMBEDDING_MODEL}) in guideline_clauses "
          f"in {time.time() - t0:.0f} s")
    return len(vectors)


def evaluate() -> str:
    from app.agents.guideline_store import PgVectorStore
    from app.database import engine
    from app.ml.embeddings import get_embedder, get_reranker
    retriever = HybridRetriever(get_index(), embedder=get_embedder(), store=PgVectorStore(engine),
                                reranker=get_reranker())
    methods = {
        "BM25 only": dict(use_bm25=True, use_dense=False, use_rerank=False),
        "Embeddings only (MiniLM + pgvector)": dict(use_bm25=False, use_dense=True, use_rerank=False),
        "Hybrid (BM25 + embeddings, RRF)": dict(use_bm25=True, use_dense=True, use_rerank=False),
        "Hybrid + cross-encoder re-ranking": dict(use_bm25=True, use_dense=True, use_rerank=True),
    }
    rows = []
    for name, flags in methods.items():
        p_sum = rr_sum = n = 0
        for feature, questions in QUESTIONS.items():
            sections = FEATURE_SECTIONS[feature]
            for q in questions:
                hits = retriever.ranked(q, None, 3, **flags)
                relevant = [c.in_sections(sections) for c in hits]
                p_sum += sum(relevant) / 3
                rr_sum += next((1 / (i + 1) for i, r in enumerate(relevant) if r), 0.0)
                n += 1
        rows.append((name, p_sum / n, rr_sum / n))
    lines = ["# Guideline retrieval evaluation", "",
             f"{sum(len(q) for q in QUESTIONS.values())} questions (3 per feature) over all "
             f"{len(get_index().clauses)} clauses, no section routing. Relevant = a clause from the sections that "
             "govern the feature (the guideline's own table of contents).", "",
             "| Method | Precision@3 | MRR |", "|---|---|---|"]
    lines += [f"| {name} | {p:.2f} | {mrr:.2f} |" for name, p, mrr in rows]
    lines += ["", "In the app, retrieval is also restricted to the governing sections first (routing), "
                  "so these numbers are the harder, unrouted case."]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def examples() -> None:
    """Three explanations as the app will show them."""
    from app.agents.contracts import Claim, RAGVerificationInput
    from app.agents.rag_verification import get_retriever, verify_against_guidelines
    retriever = get_retriever()
    print(f"\nRetriever in the app: {retriever.method}\nExample explanations:")
    out = verify_against_guidelines(RAGVerificationInput(location_id="example", category="hospital", claims=[
        Claim(feature="ramp", status="detected"), Claim(feature="stairs", status="detected"),
        Claim(feature="accessible_toilet_sign", status="not_verified")]))
    for e in out.explanations:
        print(f"\n  [{e.feature}] {e.explanation}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    if not args.eval_only:
        build()
    print("\n" + evaluate())
    examples()
    print(f"\nWritten to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
