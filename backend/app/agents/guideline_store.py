"""
The guideline clause vectors in Postgres (pgvector), for HybridRetriever.

The one place an agent-side module reads the database: the guideline corpus
is static reference data (never data about a place), so this does not break
the "agents never touch place data" rule of contracts.py.
"""

from sqlalchemy import text

from app.ml.embeddings import EMBEDDING_MODEL


class PgVectorStore:
    kind = "pgvector"

    def __init__(self, engine):
        self.engine = engine
        with engine.connect() as conn:
            n = conn.execute(text("SELECT count(*) FROM guideline_clauses WHERE model = :m"),
                             {"m": EMBEDDING_MODEL}).scalar()
        if not n:
            raise LookupError("the guideline_clauses table is empty: run scripts/build_guideline_index.py")
        self.count = n

    def nearest(self, query: list[float], ids: list[str] | None, k: int) -> list[str]:
        vector = "[" + ",".join(f"{x:.6f}" for x in query) + "]"
        sql = ("SELECT id FROM guideline_clauses WHERE model = :m "
               + ("AND id = ANY(:ids) " if ids is not None else "")
               + "ORDER BY embedding <=> CAST(:q AS vector), id LIMIT :k")
        params = {"m": EMBEDDING_MODEL, "q": vector, "k": k}
        if ids is not None:
            params["ids"] = list(ids)
        with self.engine.connect() as conn:
            return [r[0] for r in conn.execute(text(sql), params)]
