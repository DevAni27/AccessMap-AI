"""The project's web search: providers, fallback, retries and the disk cache."""

import json
import time

import pytest

from app import search


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(search, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(search.time, "sleep", lambda s: None)
    monkeypatch.setattr(search.ddgs_throttle, "wait", lambda: None)
    monkeypatch.setattr(search.serper_throttle, "wait", lambda: None)
    monkeypatch.setattr(search, "_serper_key", lambda: None)


class Providers:
    def __init__(self, monkeypatch, serper=None, ddgs=None, key="secret-key"):
        self.calls = []
        self.serper_outcomes = list(serper or [])
        self.ddgs_outcomes = list(ddgs or [])
        if key:
            monkeypatch.setattr(search, "_serper_key", lambda: key)
        monkeypatch.setattr(search, "_serper", self._serper)
        monkeypatch.setattr(search, "_ddgs", self._ddgs)

    def _next(self, name, outcomes):
        self.calls.append(name)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def _serper(self, kind, query, max_results, key):
        return self._next("serper", self.serper_outcomes)

    def _ddgs(self, kind, query, max_results):
        return self._next("ddgs", self.ddgs_outcomes)


R = [{"title": "T", "body": "B", "href": "https://a.example/"}]


def test_serper_is_used_when_there_is_a_key(monkeypatch):
    p = Providers(monkeypatch, serper=[R])
    answer = search.search_text("ruby hall pune")
    assert (answer.results, answer.provider, answer.cached) == (R, "serper", False) and p.calls == ["serper"]


def test_without_a_key_ddgs_is_the_only_provider(monkeypatch):
    p = Providers(monkeypatch, ddgs=[R], key=None)
    assert search.search_text("q").provider == "ddgs" and p.calls == ["ddgs"]
    assert search.provider_in_use().startswith("ddgs only")


def test_a_failing_provider_is_retried_once_then_the_next_is_tried(monkeypatch):
    p = Providers(monkeypatch, serper=[RuntimeError("Serper HTTP 500"), RuntimeError("Serper HTTP 500")], ddgs=[R])
    answer = search.search_text("q")
    assert p.calls == ["serper", "serper", "ddgs"] and answer.provider == "ddgs"
    assert answer.errors == ["serper: RuntimeError: Serper HTTP 500"] * 2


def test_one_retry_can_rescue_a_provider(monkeypatch):
    p = Providers(monkeypatch, serper=[TimeoutError("slow"), R])
    assert search.search_text("q").provider == "serper" and p.calls == ["serper", "serper"]


def test_all_failing_raises_with_every_reason(monkeypatch):
    Providers(monkeypatch, serper=[RuntimeError("a"), RuntimeError("b")], ddgs=[ValueError("c"), ValueError("d")])
    with pytest.raises(search.SearchError, match="serper: RuntimeError: a; serper: RuntimeError: b; ddgs: ValueError: c"):
        search.search_text("q")


def test_answers_are_cached_and_reused(monkeypatch):
    p = Providers(monkeypatch, serper=[R])
    search.search_text("Ruby Hall Pune")
    again = search.search_text("  ruby   hall pune ")              # same query, other spacing/case
    assert again.cached and again.results == R and p.calls == ["serper"]


def test_an_empty_answer_is_a_finding_and_is_cached(monkeypatch):
    p = Providers(monkeypatch, serper=[[]])
    search.search_text("q")
    assert search.search_text("q").results == [] and p.calls == ["serper"]


def test_failures_are_never_cached(monkeypatch):
    p = Providers(monkeypatch, serper=[RuntimeError("x"), RuntimeError("x"), R], ddgs=[ValueError("y"), ValueError("y")])
    with pytest.raises(search.SearchError):
        search.search_text("q")
    assert search.search_text("q").provider == "serper"


def test_old_cache_entries_expire(monkeypatch):
    p = Providers(monkeypatch, serper=[R, R])
    search.search_text("q")
    real_time = time.time
    monkeypatch.setattr(search.time, "time", lambda: real_time() + (search.CACHE_DAYS + 1) * 86400)
    assert not search.search_text("q").cached and p.calls == ["serper", "serper"]


def test_fallback_answers_are_not_reused_once_serper_is_available(monkeypatch):
    Providers(monkeypatch, ddgs=[R], key=None)
    search.search_text("q")
    p = Providers(monkeypatch, serper=[R])
    assert search.search_text("q").provider == "serper" and p.calls == ["serper"]


def test_fallback_answers_are_reused_while_there_is_no_key(monkeypatch):
    p = Providers(monkeypatch, ddgs=[R], key=None)
    search.search_text("q")
    assert search.search_text("q").cached and p.calls == ["ddgs"]


def test_text_and_image_answers_are_cached_separately(monkeypatch):
    p = Providers(monkeypatch, serper=[R, [{"image": "https://i.example/a.jpg"}]])
    search.search_text("q")
    assert search.search_images("q").results == [{"image": "https://i.example/a.jpg"}]
    assert p.calls == ["serper", "serper"]


def test_cache_can_be_bypassed(monkeypatch):
    p = Providers(monkeypatch, serper=[R, R])
    search.search_text("q")
    assert not search.search_text("q", use_cache=False).cached and p.calls == ["serper", "serper"]


def test_the_api_key_is_never_written_to_the_cache(monkeypatch, tmp_path):
    Providers(monkeypatch, serper=[R], key="super-secret-123")
    search.search_text("q")
    files = list((tmp_path / "cache").glob("*.json"))
    assert files and all("super-secret-123" not in f.read_text() for f in files)


def test_a_broken_cache_file_is_ignored(monkeypatch):
    p = Providers(monkeypatch, serper=[R, R])
    search.search_text("q")
    for f in search.CACHE_DIR.glob("*.json"):
        f.write_text("{not json")
    assert not search.search_text("q").cached and p.calls == ["serper", "serper"]


# ── Serper's answers mapped to the shapes the project uses ──────────────
class FakePost:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload
        self.sent = {}

    def __call__(self, url, headers, json, timeout):
        self.sent = {"url": url, "headers": headers, "json": json}
        return self

    def json(self):
        return self._payload


def test_serper_text_results_use_the_ddgs_shape(monkeypatch):
    post = FakePost(200, {"organic": [{"title": "Ruby Hall", "snippet": "Ramps at gate", "link": "https://r.example/"}]})
    monkeypatch.setattr(search.requests, "post", post)
    out = search._serper("text", "ruby hall pune", 10, "k")
    assert out == [{"title": "Ruby Hall", "body": "Ramps at gate", "href": "https://r.example/"}]
    assert post.sent["url"].endswith("/search") and post.sent["headers"]["X-API-KEY"] == "k"
    assert post.sent["json"] == {"q": "ruby hall pune", "gl": "in", "hl": "en", "num": 10}


def test_serper_image_results_use_the_ddgs_shape(monkeypatch):
    post = FakePost(200, {"images": [{"title": "Lobby", "imageUrl": "https://i.example/a.jpg", "thumbnailUrl": "t",
                                      "link": "https://p.example/", "imageWidth": 1200, "imageHeight": 800,
                                      "domain": "p.example"}]})
    monkeypatch.setattr(search.requests, "post", post)
    out = search._serper("images", "q", 25, "k")
    assert out == [{"title": "Lobby", "image": "https://i.example/a.jpg", "thumbnail": "t", "url": "https://p.example/",
                    "width": "1200", "height": "800", "source": "p.example"}]
    assert post.sent["url"].endswith("/images")


def test_serper_errors_raise_without_the_key(monkeypatch):
    monkeypatch.setattr(search.requests, "post", FakePost(403, {}))
    with pytest.raises(RuntimeError) as e:
        search._serper("text", "q", 10, "super-secret-123")
    assert str(e.value) == "Serper HTTP 403"


def test_serper_results_are_capped(monkeypatch):
    many = {"organic": [{"title": str(i), "snippet": "s", "link": f"https://{i}.example/"} for i in range(15)]}
    monkeypatch.setattr(search.requests, "post", FakePost(200, many))
    assert len(search._serper("text", "q", 10, "k")) == 10


def test_bypassing_the_cache_also_does_not_write_it(monkeypatch):
    Providers(monkeypatch, serper=[R])
    search.search_text("q", use_cache=False)
    assert not search.CACHE_DIR.exists() or not list(search.CACHE_DIR.glob("*.json"))
