"""Reading the pages behind search results, with every fetch faked."""

from urllib.robotparser import RobotFileParser

import pytest

from app.agents import page_evidence as pe

NAMES = ["Aga Khan Palace"]

GUIDE = """<html><head><title>Aga Khan Palace, Pune: Visitor Guide</title></head><body>
<nav><p>Home | Wheelchair travel tips for every city in the world</p></nav>
<h1>Aga Khan Palace, Pune: Visitor Guide</h1>
<h2>Wheelchair access</h2>
<p>Ramps at main entry points, accessible restrooms. Some upper floors may be less accessible in this historic building.</p>
<ul><li>Shaded seating in the gardens near the memorial.</li></ul>
<footer><p>Copyright 2026 Travel Site, all rights reserved worldwide.</p></footer>
</body></html>"""

CITY_GUIDE = """<html><head><title>Wheelchair-Accessible Pune: A Practical Guide</title></head><body>
<h1>Wheelchair-Accessible Pune</h1>
<h2>Shaniwar Wada</h2>
<p>The interior lawns are bumpy and the old stone thresholds are high for wheelchairs.</p>
<h2>Aga Khan Palace</h2>
<p>There is a ramp at the main gate and the ground floor is step-free throughout.</p>
<p>Pune also has many cafes that welcome visitors with lovely views.</p>
<h2>Getting around</h2>
<p>Auto-rickshaws cannot take a folded wheelchair easily in the old city.</p>
<p>Unlike the Aga Khan Palace, the fort has steps at every gate entrance.</p>
</body></html>"""


def test_whole_page_about_the_place_keeps_all_its_sentences_but_not_navigation():
    ex = pe.excerpts_from(GUIDE, "https://g.example/aga", NAMES)
    texts = [e.text for e in ex]
    assert "Ramps at main entry points, accessible restrooms." in texts
    assert "Shaded seating in the gardens near the memorial." in texts
    assert not any("Wheelchair travel tips" in t or "Copyright" in t for t in texts)
    assert ex[0].heading == "Wheelchair access" and ex[0].url == "https://g.example/aga"


def test_city_guides_keep_only_the_places_own_section_and_mentions():
    texts = [e.text for e in pe.excerpts_from(CITY_GUIDE, "https://g.example/pune", NAMES)]
    assert texts == ["There is a ramp at the main gate and the ground floor is step-free throughout.",
                     "Pune also has many cafes that welcome visitors with lovely views.",
                     "Unlike the Aga Khan Palace, the fort has steps at every gate entrance."]


def test_accessibility_sentences_come_first_and_pages_are_capped(monkeypatch):
    monkeypatch.setattr(pe, "MAX_EXCERPTS_PER_PAGE", 2)
    html = ("<title>Aga Khan Palace</title><p>Opening hours are nine to five every day.</p>"
            "<p>Tickets are sold at the counter near the gate.</p><p>Wheelchairs can be borrowed at the gate.</p>")
    ex = pe.excerpts_from(html, "u", NAMES)
    assert [e.text for e in ex] == ["Wheelchairs can be borrowed at the gate.", "Opening hours are nine to five every day."]


def test_nested_blocks_are_not_merged_into_new_sentences():
    html = ("<title>Aga Khan Palace</title><ul><li>Entry details for all visitors here "
            "<p>Ramp at the main gate of the palace.</p></li></ul>")
    assert sorted(e.text for e in pe.excerpts_from(html, "u", NAMES)) == [
        "Entry details for all visitors here", "Ramp at the main gate of the palace."]


def test_names_place_needs_whole_distinctive_words():
    assert pe.names_place("Visit the Aga Khan Palace today", NAMES)
    assert not pe.names_place("A palace in Pune", NAMES)                 # "palace" alone is one word of three
    assert not pe.names_place("Khanna Palace", NAMES)                     # not a whole-word match for "khan"
    assert pe.names_place("COEP campus ramps", ["COEP"])


def test_duplicate_sentences_are_kept_once():
    html = "<title>Aga Khan Palace</title><p>Ramps at the main gate of the palace grounds.</p>" * 2
    assert len(pe.excerpts_from(html, "u", NAMES)) == 1


# ── reading pages ───────────────────────────────────────────────────────
class Web:
    def __init__(self, pages, robots_txt=None):
        self.pages, self.robots_txt, self.fetched, self.robots_calls = pages, robots_txt, [], []

    def fetch(self, url):
        self.fetched.append(url)
        value = self.pages.get(url)
        if value is None:
            raise ValueError("HTTP 404")
        return url, value

    def robots(self, root):
        self.robots_calls.append(root)
        if self.robots_txt is None:
            return None
        parser = RobotFileParser()
        parser.parse(self.robots_txt.splitlines())
        return parser


def test_reads_open_pages_and_never_fetches_snippet_only_sites():
    web = Web({"https://g.example/aga": GUIDE})
    urls = ["https://www.tripadvisor.in/Attraction_Review-Aga_Khan", "https://www.justdial.com/Pune/x",
            "https://g.example/aga"]
    ev = pe.read_pages(urls, NAMES, fetch=web.fetch, robots=web.robots)
    assert web.fetched == ["https://g.example/aga"] and ev.pages_read == ["https://g.example/aga"]
    assert ev.skipped[0].endswith("snippet only (site terms forbid automated access)")
    assert ev.status.startswith("ok (1 of 3 pages read,") and "mention accessibility" in ev.status


def test_robots_txt_is_respected_and_asked_once_per_site():
    web = Web({"https://g.example/a": GUIDE, "https://g.example/b": GUIDE}, robots_txt="User-agent: *\nDisallow: /b")
    ev = pe.read_pages(["https://g.example/a", "https://g.example/b"], NAMES, fetch=web.fetch, robots=web.robots)
    assert web.fetched == ["https://g.example/a"] and ev.skipped == ["https://g.example/b: robots.txt"]
    assert web.robots_calls == ["https://g.example/"]


def test_page_limit(monkeypatch):
    monkeypatch.setattr(pe, "MAX_PAGES", 2)
    web = Web({f"https://s{i}.example/": GUIDE for i in range(4)})
    ev = pe.read_pages([f"https://s{i}.example/" for i in range(4)], NAMES, fetch=web.fetch, robots=web.robots)
    assert len(ev.pages_read) == 2


@pytest.mark.parametrize("urls, pages, expected", [
    ([], {}, "ok: no relevant result pages to read"),
    (["https://a.example/"], {}, "unavailable: none of the pages loaded (1 failed)"),
    (["https://www.zomato.com/x"], {}, "ok: no page could be read (snippet-only sites or robots.txt)"),
])
def test_statuses(urls, pages, expected):
    web = Web(pages)
    assert pe.read_pages(urls, NAMES, fetch=web.fetch, robots=web.robots).status == expected


def test_a_failed_page_does_not_stop_the_others():
    web = Web({"https://b.example/": GUIDE})
    ev = pe.read_pages(["https://a.example/", "https://b.example/"], NAMES, fetch=web.fetch, robots=web.robots)
    assert ev.pages_read == ["https://b.example/"] and ev.skipped == ["https://a.example/: HTTP 404"]
    assert ev.status.startswith("ok (1 of 2 pages read")
    assert ev.to_dict()["excerpts"][0]["url"] == "https://b.example/"


def test_snippet_only_matches_subdomains_not_lookalikes():
    assert pe.is_snippet_only("https://m.facebook.com/x")
    assert pe.is_snippet_only("https://www.tripadvisor.in/x")
    assert not pe.is_snippet_only("https://notfacebook.com/x")
