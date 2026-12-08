"""
The two small language models of the RAG step (Step 4), loaded once.

    Embedder   sentence-transformers/all-MiniLM-L6-v2: text -> 384-number vector
               (the size the pgvector column is declared with, see contracts.py).
               Similar meaning -> nearby vectors, so "wheelchair ramp slope"
               finds a clause about "gradient of the ramp" with no shared word.
    Reranker   cross-encoder/ms-marco-MiniLM-L-6-v2: reads (question, passage)
               TOGETHER and scores how well the passage answers it. Too slow to
               run over a whole corpus, precise on a short list: so it re-orders
               the few candidates that BM25 + embeddings retrieved.

Both are ~90 MB, downloaded once from Hugging Face, and run on the GPU if
there is one (CPU is fine too: the corpus is 294 clauses).
"""

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DIMENSIONS = 384


class Embedder:
    def __init__(self, name: str = EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, v)) for v in vectors]


class Reranker:
    def __init__(self, name: str = RERANK_MODEL):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(name)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self.model.predict([(query, p) for p in passages], show_progress_bar=False)]


_embedder = None
_reranker = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


def get_reranker() -> Reranker:
    global _reranker
    if _reranker is None:
        _reranker = Reranker()
    return _reranker
