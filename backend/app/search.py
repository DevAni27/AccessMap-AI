"""
Web search for the whole project: one place, two providers, a disk cache.

Why (search probe, Dec 7): the free `ddgs` library reads public search
engines' result pages; from our connection DuckDuckGo, Brave, Mojeek and
Startpage refused every query and only "auto" mode worked 8 times in 10.
So:

  1. Serper (Google results as JSON; free key, no card) when SERPER_API_KEY
     is set in .env. Region: Google India ("gl": "in").
  2. ddgs (auto mode, us-en: better than in-en in the probe) as the fallback,
     and the only provider when there is no key.
  3. Every successful answer is cached on disk for CACHE_DAYS, so reruns,
     seeding and the demo reuse it: fewer calls, no dependence on a search
     engine's mood at demo time. An answer from the fallback is not reused
     once Serper is available (Serper's answer is better).
  4. A provider that fails is retried once after RETRY_WAIT seconds, then
     the next provider is tried. If all fail: SearchError.

Results use ddgs's shapes so callers do not care who answered:
  text:   {"title", "body", "href"}
  images: {"title", "image", "thumbnail", "url", "width", "height", "source"}

The API key is read from settings and is never logged or cached.
"""

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

from app.http_utils import Throttle

CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "search_cache"
CACHE_DAYS = 7
RETRY_WAIT = 3.0
SERPER_URL = "https://google.serper.dev"
SERPER_TIMEOUT = 20
DDGS_REGION = "us-en"

ddgs_throttle = Throttle(2.0)      # back-to-back ddgs calls get blocked
serper_throttle = Throttle(0.2)


class SearchError(RuntimeError):
    """No provider could answer (the reasons of every attempt are in the message)."""


@dataclass
class SearchAnswer:
    results: list[dict]
    provider: str                  # "serper" | "ddgs"
    cached: bool = False
    errors: list[str] = field(default_factory=list)   # failed attempts before this answer


def _serper_key() -> str | None:
    from app.config import settings
    return getattr(settings, "serper_api_key", None) or None


# ── providers ─────────────────────────────────────────────────────────────
def _serper(kind: str, query: str, max_results: int, key: str) -> list[dict]:
    serper_throttle.wait()
    r = requests.post(
        f"{SERPER_URL}/{'search' if kind == 'text' else 'images'}",
        headers={"X-API-KEY": key, "Content-Type": "application/json"},
        json={"q": query, "gl": "in", "hl": "en", "num": max_results},
        timeout=SERPER_TIMEOUT,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"Serper HTTP {r.status_code}")
    data = r.json()
    if kind == "text":
        return [{"title": x.get("title", ""), "body": x.get("snippet", ""), "href": x.get("link", "")}
                for x in data.get("organic", [])][:max_results]
    return [{"title": x.get("title", ""), "image": x.get("imageUrl", ""),
             "thumbnail": x.get("thumbnailUrl", ""), "url": x.get("link", ""),
             "width": str(x.get("imageWidth", "")), "height": str(x.get("imageHeight", "")),
             "source": x.get("source", "") or x.get("domain", "")}
            for x in data.get("images", [])][:max_results]


def _ddgs(kind: str, query: str, max_results: int) -> list[dict]:
    from ddgs import DDGS
    ddgs_throttle.wait()
    engine = DDGS()
    if kind == "text":
        return list(engine.text(query, region=DDGS_REGION, backend="auto", max_results=max_results) or [])
    return list(engine.images(query, region=DDGS_REGION, max_results=max_results) or [])


# ── cache ─────────────────────────────────────────────────────────────────
def _cache_path(kind: str, query: str, max_results: int) -> Path:
    digest = hashlib.sha1(f"{kind}|{max_results}|{' '.join(query.lower().split())}".encode()).hexdigest()
    return CACHE_DIR / f"{kind}-{digest[:20]}.json"


def _read_cache(path: Path, serper_available: bool) -> SearchAnswer | None:
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if time.time() - entry.get("saved_at", 0) > CACHE_DAYS * 86400:
        return None
    if serper_available and entry.get("provider") != "serper":
        return None                                  # a better answer is available now
    return SearchAnswer(results=entry.get("results", []), provider=entry.get("provider", "?"), cached=True)


def _write_cache(path: Path, query: str, answer: SearchAnswer) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"query": query, "provider": answer.provider, "saved_at": time.time(),
                                    "results": answer.results}, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass                                         # a cache that cannot be written is not an error


# ── public ────────────────────────────────────────────────────────────────
def _search(kind: str, query: str, max_results: int, use_cache: bool) -> SearchAnswer:
    key = _serper_key()
    path = _cache_path(kind, query, max_results)
    if use_cache:
        hit = _read_cache(path, serper_available=bool(key))
        if hit is not None:
            return hit

    providers = ([("serper", lambda: _serper(kind, query, max_results, key))] if key else []) + \
        [("ddgs", lambda: _ddgs(kind, query, max_results))]
    errors: list[str] = []
    for name, call in providers:
        for attempt in range(2):
            try:
                results = call()
            except Exception as e:
                errors.append(f"{name}: {type(e).__name__}: {str(e)[:80]}")
                if attempt == 0:
                    time.sleep(RETRY_WAIT)
                continue
            answer = SearchAnswer(results=results, provider=name, errors=errors)
            if use_cache:
                _write_cache(path, query, answer)
            return answer
    raise SearchError("; ".join(errors))


def search_text(query: str, max_results: int = 10, use_cache: bool = True) -> SearchAnswer:
    return _search("text", query, max_results, use_cache)


def search_images(query: str, max_results: int = 25, use_cache: bool = True) -> SearchAnswer:
    return _search("images", query, max_results, use_cache)


def provider_in_use() -> str:
    return "serper (Google) with ddgs fallback" if _serper_key() else "ddgs only (no SERPER_API_KEY in .env)"
