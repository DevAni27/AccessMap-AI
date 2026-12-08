"""
Guideline retrieval: the "R" in the RAG Verification agent.

The corpus is the Harmonised Guidelines & Standards for Universal
Accessibility in India 2021 (MoHUA), split into clauses by
scripts/build_guidelines.py and stored as data/guidelines/hg2021_clauses.json:

    [{"id": "4.7.2", "section": "4.7", "title": "...", "page": 172, "text": "..."}, ...]

Retrieval is two-stage and fully local (no model download, no API call):
  1. Section routing: every feature maps to the guideline sections that
     govern it (from the document's own table of contents), e.g. ramp ->
     3.10 External Ramps, 4.6 Internal Ramps. Only clauses in those sections
     are candidates, so a "ramp" question can never cite the toilet chapter.
  2. BM25 ranking of those candidates against a feature-specific query.
     If routing finds nothing (e.g. the PDF's numbering differs), it falls
     back to BM25 over the whole corpus.

Step 4 adds the semantic half (HybridRetriever below):
  3. Dense retrieval: every clause is embedded once with MiniLM (384-d) and
     stored in Postgres with pgvector (scripts/build_guideline_index.py);
     the feature query is embedded and the nearest clauses are found with
     pgvector's cosine distance, inside the routed sections.
  4. Reciprocal rank fusion of the BM25 and dense rankings: a clause that
     both methods like comes first, and neither method's raw score scale
     matters.
  5. A cross-encoder re-reads the few fused candidates together with the
     query and puts the most relevant first.
Each later stage is optional: without the database table the vectors are
computed in memory; without the models it is BM25 alone (and says so).
"""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

CORPUS_PATH = Path(__file__).resolve().parents[2] / "data" / "guidelines" / "hg2021_clauses.json"
SOURCE_NAME = "Harmonised Guidelines & Standards for Universal Accessibility in India 2021 (MoHUA)"

# feature -> guideline sections or clauses (Harmonised Guidelines 2021 table of
# contents); a clause id like "4.9.2" also covers its parts "4.9.2#2", ...
FEATURE_SECTIONS: dict[str, tuple[str, ...]] = {
    "accessible_entrance": ("4.1", "3.3"),            # Building Entrances, Site Entrances
    "stairs": ("4.5",),                               # Staircase
    "ramp": ("3.10", "4.6", "3.7"),                   # External / Internal / Kerb Ramps
    "lift_or_elevator_sign": ("4.7.1", "4.7.2", "4.7.4", "4.7.8"),  # Lifts: size, door, controls, signage
    "handrail": ("3.11",),                            # Handrails and Grab Bars
    "accessible_toilet_sign": ("4.9.1", "4.9.2", "4.9.5", "4.9.6", "4.9.7", "3.13.2"),  # general, public toilets,
                                                      # doors, WC, grab bars, external accessible sanitation
    "accessible_parking_sign": ("3.4",),              # Parking
    "pathway_obstruction": ("3.5", "3.6", "4.4"),     # Access Routes, Levels & Gratings, Corridors
    "accessible_internal_movement": ("4.4", "4.10"),  # Internal Corridors, Internal Doors
    "accessible_seating": ("4.2",),                   # Waiting Areas and Seating Spaces
}

# what to look for inside those sections
FEATURE_QUERIES: dict[str, str] = {
    "accessible_entrance": "accessible entrance step free level entrance door width wheelchair",
    "stairs": "staircase steps riser tread nosing handrail",
    "ramp": "ramp gradient slope width landing handrail wheelchair",
    "lift_or_elevator_sign": "lift car size door width control buttons wheelchair",
    "handrail": "handrail grab bar height diameter both sides",
    "accessible_toilet_sign": "accessible public toilet wheelchair WC grab bar door turning space",
    "accessible_parking_sign": "accessible parking bay reserved width signage drop off entrance",
    "pathway_obstruction": "walkway clear width obstruction free surface level",
    "accessible_internal_movement": "corridor clear width door wheelchair turning space",
    "accessible_seating": "seating waiting area wheelchair space counter height",
}

_STOPWORDS = set("a an and are as at be by for from has have in is it its of on or shall should "
                 "the to with which where when this that these those than be been all any".split())
_TOKEN = re.compile(r"[a-z]+")


def tokenize(text: str) -> list[str]:
    tokens = []
    for t in _TOKEN.findall(text.lower()):
        if len(t) < 2 or t in _STOPWORDS:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]                      # ramps -> ramp, handrails -> handrail
        tokens.append(t)
    return tokens


@dataclass(frozen=True)
class Clause:
    id: str
    section: str
    title: str
    page: int | None
    text: str

    @property
    def base_id(self) -> str:
        """ "4.9.2#3" -> "4.9.2", "3.10.6b" -> "3.10.6" """
        return re.sub(r"[a-z]$", "", self.id.split("#")[0])

    def in_sections(self, sections: tuple[str, ...]) -> bool:
        base = self.base_id
        return any(base == s or base.startswith(s + ".") for s in sections)


class BM25:
    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in documents]
        self.lengths = [len(d) for d in documents]
        self.avg = (sum(self.lengths) / len(documents)) if documents else 0.0
        df = Counter(t for d in documents for t in set(d))
        n = len(documents)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: list[str], i: int) -> float:
        tf, length = self.tf[i], self.lengths[i]
        s = 0.0
        for t in set(query):
            f = tf.get(t, 0)
            if f:
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / (self.avg or 1)))
        return s


class GuidelineIndex:
    def __init__(self, clauses: list[Clause]):
        self.clauses = clauses
        # the title counts twice: "Lift Door" says more about a clause than one mention in its text
        self.bm25 = BM25([tokenize(f"{c.title} {c.title} {c.text}") for c in clauses])

    def search(self, query: str, k: int = 3, sections: tuple[str, ...] | None = None) -> list[Clause]:
        q = tokenize(query)
        pool = [i for i, c in enumerate(self.clauses) if sections is None or c.in_sections(sections)]
        scored = [(self.bm25.score(q, i), i) for i in pool]
        scored = [(s, i) for s, i in scored if s > 0]
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [self.clauses[i] for _, i in scored[:k]]

    def for_feature(self, feature: str, category: str = "", k: int = 3) -> list[Clause]:
        query = f"{FEATURE_QUERIES.get(feature, feature.replace('_', ' '))} {category}"
        sections = FEATURE_SECTIONS.get(feature)
        hits = self.search(query, k, sections) if sections else []
        return hits or self.search(query, k)


class CorpusMissing(RuntimeError):
    pass


def load_clauses(path: Path = CORPUS_PATH) -> list[Clause]:
    if not path.exists():
        raise CorpusMissing(f"guideline corpus not found at {path}; run scripts/build_guidelines.py")
    raw = json.loads(path.read_text(encoding="utf-8"))
    clauses = [Clause(id=str(r["id"]), section=str(r.get("section") or ""), title=str(r.get("title") or ""),
                      page=r.get("page"), text=str(r["text"])) for r in raw if r.get("text")]
    if not clauses:
        raise CorpusMissing(f"guideline corpus at {path} is empty")
    return clauses


@lru_cache(maxsize=1)
def get_index() -> GuidelineIndex:
    return GuidelineIndex(load_clauses())


# ── hybrid retrieval (Step 4) ─────────────────────────────────────────────
RRF_K = 60           # the usual reciprocal-rank-fusion constant
CANDIDATES = 8       # fused candidates the cross-encoder re-reads


def clause_text(c: Clause) -> str:
    """What is embedded / re-ranked for a clause."""
    return f"{c.title}. {c.text}"


def feature_query(feature: str, category: str = "") -> str:
    return f"{FEATURE_QUERIES.get(feature, feature.replace('_', ' '))} {category}".strip()


def rrf(*rankings: list[str], k: int = RRF_K) -> list[str]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    score: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=lambda d: (-score[d], d))


class MemoryVectorStore:
    """Clause vectors in memory (normalised, so cosine = dot product)."""
    kind = "in-memory vectors"

    def __init__(self, ids: list[str], vectors: list[list[float]]):
        self.vectors = dict(zip(ids, vectors))

    def nearest(self, query: list[float], ids: list[str] | None, k: int) -> list[str]:
        pool = ids if ids is not None else list(self.vectors)
        scored = [(sum(a * b for a, b in zip(query, self.vectors[i])), i) for i in pool if i in self.vectors]
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [i for _, i in scored[:k]]


class HybridRetriever:
    """BM25 + dense vectors (pgvector or memory), fused, then re-ranked.
    embedder / store / reranker may be None: that stage is then skipped."""

    def __init__(self, index: GuidelineIndex, embedder=None, store=None, reranker=None):
        self.index = index
        self.embedder = embedder if store is not None else None
        self.store = store
        self.reranker = reranker
        self.by_id = {c.id: c for c in index.clauses}

    @property
    def method(self) -> str:
        parts = ["BM25"]
        if self.store is not None:
            parts.append(f"MiniLM embeddings ({self.store.kind})")
        if self.reranker is not None:
            parts.append("cross-encoder re-ranking")
        return " + ".join(parts)

    def ranked(self, query: str, sections: tuple[str, ...] | None, k: int,
               use_bm25: bool = True, use_dense: bool = True, use_rerank: bool = True) -> list[Clause]:
        pool = [c.id for c in self.index.clauses if sections is None or c.in_sections(sections)]
        rankings = []
        if use_bm25:
            rankings.append([c.id for c in self.index.search(query, CANDIDATES * 2, sections)])
        if use_dense and self.store is not None:
            vector = self.embedder.encode([query])[0]
            rankings.append(self.store.nearest(vector, pool, CANDIDATES * 2))
        fused = [self.by_id[i] for i in rrf(*rankings)[:CANDIDATES] if i in self.by_id]
        if use_rerank and self.reranker is not None and len(fused) > 1:
            scores = self.reranker.score(query, [clause_text(c) for c in fused])
            fused = [c for _, c in sorted(zip(scores, fused), key=lambda t: -t[0])]
        return fused[:k]

    def for_feature(self, feature: str, category: str = "", k: int = 3) -> list[Clause]:
        query = feature_query(feature, category)
        sections = FEATURE_SECTIONS.get(feature)
        hits = self.ranked(query, sections, k) if sections else []
        return hits or self.ranked(query, None, k)


_REQUIREMENT = re.compile(r"\b(shall|should|must|minimum|maximum|at least|not (be )?(less|more) than|not exceed|"
                          r"provided|required|mm|cm|m\b|%|1:\d+)", re.IGNORECASE)
_OFF_TOPIC = re.compile(r"\bTable \d|\bchild(ren)?\b|\burinals?\b|^\(?refer|^see ", re.IGNORECASE)
# 4+ capitalised words in a row inside a sentence = labels of a figure that the
# PDF extraction ran into the text ("it shall Warning Tiles Landing Up Landing be")
_FIGURE_LABELS = re.compile(r"\b[a-z]+ (?:[A-Z][a-z]+ ){3,}[a-z]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z(a-z0-9])")


def sentences_of(text: str) -> list[str]:
    parts = [" ".join(p.split()) for p in _SENTENCE_SPLIT.split(text)]
    return [p for p in parts if 25 <= len(p) <= 320]


def requirement_sentences(query: str, clauses: list[Clause], reranker=None, n: int = 1) -> list[tuple[str, Clause]]:
    """The clause sentence(s) that best state a requirement for the query:
    verbatim, so every number in an explanation is the guideline's own."""
    candidates = [(s, c) for c in clauses for s in sentences_of(c.text)]
    if not candidates:
        return [(" ".join(c.text.split())[:300], c) for c in clauses[:n]]
    if reranker is not None:
        relevance = reranker.score(query, [s for s, _ in candidates])
    else:
        q = set(tokenize(query))
        relevance = [len(q & set(tokenize(s))) for s, _ in candidates]
    # Tiers first, model score only within a tier (a cross-encoder's raw
    # scores are logits on an arbitrary scale, so a fixed bonus cannot
    # outweigh them): 0 = clean requirement ("shall", a dimension),
    # 1 = clean description, 2 = off-topic (children's sizes, urinals,
    # table dumps, "refer to") or PDF figure labels run into the text.
    def tier(sentence: str) -> int:
        if _OFF_TOPIC.search(sentence) or _FIGURE_LABELS.search(sentence):
            return 2
        return 0 if _REQUIREMENT.search(sentence) else 1

    rank = sorted(range(len(candidates)),
                  key=lambda i: (tier(candidates[i][0]), -relevance[i], clauses.index(candidates[i][1]), i))
    picked, used = [], set()
    for i in rank:
        if candidates[i][0] not in used:
            used.add(candidates[i][0])
            picked.append(candidates[i])
        if len(picked) == n:
            break
    return picked
