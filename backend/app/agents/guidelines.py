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

Why BM25 and not embeddings: the vocabulary here is technical and literal
("ramp", "gradient", "handrail", "grab bar"), the corpus is one document,
and lexical scores are explainable in a viva. It also keeps the backend
free of a 400 MB torch install.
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
