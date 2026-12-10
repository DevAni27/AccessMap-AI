"""Official-website evidence with every network call faked."""

from urllib.robotparser import RobotFileParser

import pytest
from bs4 import BeautifulSoup

from app.agents import website_evidence as we


@pytest.fixture(autouse=True)
def no_throttle(monkeypatch):
    monkeypatch.setattr(we.site_throttle, "wait", lambda: None)


# ── URLs, domains, names ───────────────────────────────────────────────
@pytest.mark.parametrize("raw, expected", [
    ("rubyhall.com", "https://rubyhall.com/"),
    ("https://www.RubyHall.com/about", "https://www.rubyhall.com/about"),
    ("http://x.org;https://y.org", "http://x.org/"),
    ("", None), ("not a url", None),
])
def test_normalise_url(raw, expected):
    assert we.normalise_url(raw) == expected


def test_directory_sites_are_never_official():
    assert we.is_directory_site("https://www.justdial.com/Pune/Ruby-Hall")
    assert we.is_directory_site("https://en.m.wikipedia.org/wiki/Ruby_Hall")
    assert not we.is_directory_site("https://www.rubyhall.com/")
    assert not we.is_directory_site("https://notjustdial.com/")


@pytest.mark.parametrize("url, names, ok", [
    ("https://www.rubyhall.com/", ["Ruby Hall Clinic"], True),
    ("https://jehangirhospital.com/", ["Jehangir Hospital"], True),
    ("https://www.coep.org.in/", ["College of Engineering Pune"], True),        # initials incl. "of"
    ("https://sims.edu/", ["Symbiosis Institute of Management Studies"], True),  # initials without "of"
    ("https://www.phoenixmarketcity.com/pune", ["Phoenix Avenue of Stars", "Phoenix Marketcity"], True),
    ("https://www.kumarpacificmall.com/", ["Kumar Pacific Mall"], True),
    ("https://www.townhall.com/", ["Ruby Hall Clinic"], False),                 # shares only a short word
    ("https://www.pune-hospitals.com/", ["Ruby Hall Clinic"], False),
    ("https://abc.com/", ["Pune Hospital"], False),                             # nothing distinctive
])
def test_domain_must_carry_the_name(url, names, ok):
    assert we.domain_matches_name(url, names) is ok


# ── finding the website ─────────────────────────────────────────────────
def no_search(query):
    raise AssertionError("search must not be used")


def test_osm_website_comes_first():
    url, via, _ = we.find_website({"website": "www.rubyhall.com", "wikidata": "Q1"}, ["Ruby Hall Clinic"],
                                  search=no_search, wikidata=lambda q: "https://other.org")
    assert (url, via) == ("https://www.rubyhall.com/", "osm")


def test_contact_website_tag_counts_too():
    url, via, _ = we.find_website({"contact:website": "https://dmhospital.org"}, ["X"], search=no_search)
    assert via == "osm" and url == "https://dmhospital.org/"


def test_wikidata_is_second():
    url, via, _ = we.find_website({"wikidata": "Q42"}, ["Aga Khan Palace"], search=no_search,
                                  wikidata=lambda q: "https://agakhanpalace.org" if q == "Q42" else None)
    assert (url, via) == ("https://agakhanpalace.org/", "wikidata")


def test_directory_website_in_osm_is_skipped_with_a_note():
    url, via, notes = we.find_website({"website": "https://www.justdial.com/x"}, ["Ruby Hall Clinic"],
                                      search=lambda q: ["https://www.rubyhall.com/doctors"])
    assert (url, via) == ("https://www.rubyhall.com/", "search")
    assert "directory site" in notes[0]


def test_search_takes_the_first_result_carrying_the_name():
    results = ["https://www.justdial.com/ruby", "https://en.wikipedia.org/wiki/Ruby_Hall_Clinic",
               "https://www.townhall.com/", "https://www.rubyhall.com/contact-us"]
    url, via, _ = we.find_website({}, ["Ruby Hall Clinic"], search=lambda q: results)
    assert (url, via) == ("https://www.rubyhall.com/", "search")


def test_no_site_and_failures_are_reported():
    def broken(q):
        raise RuntimeError("blocked")
    def broken_wikidata(q):
        raise TimeoutError()
    url, via, notes = we.find_website({"wikidata": "Q5"}, ["Ruby Hall Clinic"], search=broken, wikidata=broken_wikidata)
    assert (url, via) == (None, "none")
    assert any("Wikidata lookup failed" in n for n in notes) and any("search failed" in n for n in notes)


def test_invalid_wikidata_ids_are_not_looked_up():
    url, via, _ = we.find_website({"wikidata": "nonsense"}, ["Zzz"], search=lambda q: [],
                                  wikidata=lambda q: pytest.fail("must not be called"))
    assert via == "none"


# ── parsing ─────────────────────────────────────────────────────────────
HOME = """<html><head><meta property="og:image" content="/img/front.jpg"></head><body>
<nav><a href="/about-us">About Us</a> <a href="/facilities">Our Facilities</a>
<a href="https://other.com/facilities">Partner</a> <a href="/brochure.pdf">Brochure</a>
<a href="mailto:x@y.z">Mail</a> <a href="/careers">Careers</a> <a href="#top">Top</a>
<a href="/patient-services/wheelchair-access">Wheelchair access</a></nav>
<script>var x = "Ramps everywhere in this script text";</script>
<p>Ruby Hall Clinic is a multi-speciality hospital in Pune. Wheelchairs are available at the main entrance.</p>
<p>Short.</p>
<img src="/img/logo.png" alt="Ruby Hall"><img src="/img/lobby.jpg" alt="Main lobby with ramp">
<img src="/img/tiny.jpg" width="40" height="40"><img data-src="/img/lift.webp" alt="Lift lobby">
<img src="data:image/png;base64,xx"><img src="/img/icon-phone.png"><img src="/img/plan.svg">
</body></html>"""


def soup(html=HOME):
    return BeautifulSoup(html, "html.parser")


def test_sentences_skip_scripts_and_short_fragments():
    sentences = we.page_sentences(soup())
    assert "Wheelchairs are available at the main entrance." in sentences
    assert "Ruby Hall Clinic is a multi-speciality hospital in Pune." in sentences
    assert not any("script text" in s for s in sentences) and "Short." not in sentences


def test_photos_skip_logos_icons_tiny_vector_and_inline_images():
    photos = we.page_photos(soup(), "https://www.rubyhall.com/")
    urls = [p.url for p in photos]
    assert urls == ["https://www.rubyhall.com/img/lobby.jpg", "https://www.rubyhall.com/img/lift.webp",
                    "https://www.rubyhall.com/img/front.jpg"]
    assert photos[0].alt == "Main lobby with ramp" and photos[0].page == "https://www.rubyhall.com/"


def test_links_stay_on_site_and_are_ranked_by_relevance():
    links = we.ranked_links(soup(), "https://www.rubyhall.com/", "rubyhall.com")
    assert links == ["https://www.rubyhall.com/patient-services/wheelchair-access",
                     "https://www.rubyhall.com/facilities", "https://www.rubyhall.com/about-us"]


def test_link_scores():
    assert we.link_score("https://x.com/accessibility", "") > we.link_score("https://x.com/facilities", "")
    assert we.link_score("https://x.com/careers", "Join us") == 0


# ── crawling ────────────────────────────────────────────────────────────
def page(text, links=""):
    return f"<html><body>{links}<p>{text}</p></body></html>"


class Site:
    def __init__(self, pages, robots_txt=None):
        self.pages = pages
        self.fetched = []
        self.robots_txt = robots_txt

    def fetch(self, url):
        self.fetched.append(url)
        value = self.pages.get(url)
        if value is None:
            raise ValueError("HTTP 404")
        if isinstance(value, tuple):          # (redirected url, html)
            return value
        return url, value

    def robots(self, root):
        if self.robots_txt is None:
            return None
        parser = RobotFileParser()
        parser.parse(self.robots_txt.splitlines())
        return parser


ROOT = "https://www.rubyhall.com/"
LINKS = ('<a href="/facilities">Facilities</a><a href="/visitors">Visitors</a>'
         '<a href="/accessibility">Accessibility</a><a href="/careers">Careers</a>')


def test_crawl_reads_the_relevant_pages_with_sources():
    site = Site({
        ROOT: page("Welcome to the hospital in central Pune city.", LINKS),
        ROOT + "accessibility": page("Ramps are provided at all entrances of the hospital."),
        ROOT + "facilities": page("Lifts connect all floors of the main building."),
        ROOT + "visitors": page("Welcome to the hospital in central Pune city."),   # duplicate sentence
    })
    ev = we.crawl_website(ROOT, "osm", fetch=site.fetch, robots=site.robots)
    assert site.fetched == [ROOT, ROOT + "accessibility", ROOT + "facilities", ROOT + "visitors"]
    assert ev.pages == site.fetched                       # careers is never followed
    texts = {s.text: s for s in ev.sentences}
    assert texts["Ramps are provided at all entrances of the hospital."].url == ROOT + "accessibility"
    assert texts["Ramps are provided at all entrances of the hospital."].mentions_access
    assert not texts["Welcome to the hospital in central Pune city."].mentions_access
    assert len(ev.sentences) == 3                         # duplicate kept once
    assert ev.status == ("ok (website rubyhall.com via osm: 4 pages, 3 sentences, "
                         "2 mention accessibility, 0 photos)")


def test_page_limit(monkeypatch):
    monkeypatch.setattr(we, "MAX_PAGES", 2)
    site = Site({ROOT: page("Home page of the hospital in Pune city.", LINKS),
                 ROOT + "accessibility": page("Ramps are provided at all entrances."),
                 ROOT + "facilities": page("Lifts connect all floors of the building.")})
    ev = we.crawl_website(ROOT, "osm", fetch=site.fetch, robots=site.robots)
    assert len(ev.pages) == 2


def test_robots_txt_is_respected():
    site = Site({ROOT: page("Home page of the hospital in Pune city.", LINKS),
                 ROOT + "accessibility": page("Ramps are provided at all entrances."),
                 ROOT + "facilities": page("Lifts connect all floors of the building.")},
                robots_txt="User-agent: *\nDisallow: /accessibility")
    ev = we.crawl_website(ROOT, "osm", fetch=site.fetch, robots=site.robots)
    assert ROOT + "accessibility" not in site.fetched
    assert ev.skipped[0] == ROOT + "accessibility: robots.txt"


def test_a_site_that_forbids_everything_is_not_read():
    site = Site({ROOT: page("x" * 50)}, robots_txt="User-agent: *\nDisallow: /")
    ev = we.crawl_website(ROOT, "osm", fetch=site.fetch, robots=site.robots)
    assert site.fetched == [] and "robots.txt does not allow" in ev.status


def test_homepage_failure_is_unavailable():
    ev = we.crawl_website(ROOT, "search", fetch=Site({}).fetch, robots=lambda r: None)
    assert ev.status == "unavailable: website rubyhall.com did not load (HTTP 404)"


def test_failed_subpages_are_skipped_and_noted():
    site = Site({ROOT: page("Home page of the hospital in Pune city.", LINKS),
                 ROOT + "facilities": page("Lifts connect all floors of the building.")})
    ev = we.crawl_website(ROOT, "osm", fetch=site.fetch, robots=site.robots)
    assert ROOT + "facilities" in ev.pages
    assert f"{ROOT}accessibility: HTTP 404" in ev.skipped


def test_redirect_to_another_domain_is_followed_for_the_home_page_only():
    home = page("Home page of the hospital in Pune city.",
                '<a href="https://new.rubyhall.in/facilities">F</a><a href="https://www.rubyhall.com/facilities">Old</a>')
    site = Site({ROOT: ("https://new.rubyhall.in/", home),
                 "https://new.rubyhall.in/facilities": page("Lifts connect all floors of the building.")})
    ev = we.crawl_website(ROOT, "osm", fetch=site.fetch, robots=site.robots)
    assert ev.pages == ["https://new.rubyhall.in/", "https://new.rubyhall.in/facilities"]


def candidates_of(*items, notes_to_add=()):
    def gen(tags, names, notes):
        notes.extend(notes_to_add)
        yield from items
    return gen


def crawl_by_site(results):
    """Fake crawler: website -> status (or exception); records require_city."""
    calls = []

    def crawl(website, via, require_city=False):
        calls.append((website, via, require_city))
        outcome = results[website]
        if isinstance(outcome, Exception):
            raise outcome
        return we.WebsiteEvidence(website=website, found_via=via, status=outcome,
                                  pages=[website] if outcome.startswith("ok") else [])
    crawl.calls = calls
    return crawl


def test_collect_reads_the_first_candidate_that_works():
    crawl = crawl_by_site({"https://a.org/": "ok (read)"})
    ev = we.collect_website_evidence({}, ["X"], candidates=candidates_of(("https://a.org/", "osm")), crawl=crawl)
    assert ev.status == "ok (read)" and crawl.calls == [("https://a.org/", "osm", False)]


def test_a_site_that_does_not_load_is_followed_by_the_next_candidate():
    crawl = crawl_by_site({"https://www.rubyhall.com/": "unavailable: website rubyhall.com did not load (ConnectTimeout)",
                           "https://rubyhall.in/": "ok (read)"})
    ev = we.collect_website_evidence({}, ["Ruby Hall Clinic"], crawl=crawl, candidates=candidates_of(
        ("https://www.rubyhall.com/", "osm"), ("https://rubyhall.in/", "search")))
    assert ev.status == "ok (read)"
    assert crawl.calls[1] == ("https://rubyhall.in/", "search", True)        # search finds must mention Pune
    assert "tried first: rubyhall.com (osm) unavailable" in ev.skipped[0]


def test_only_rejected_sites_means_no_website():
    crawl = crawl_by_site({"https://vaishali.nic.in/": "rejected: vaishali.nic.in does not mention Pune"})
    ev = we.collect_website_evidence({}, ["Vaishali"], crawl=crawl,
                                     candidates=candidates_of(("https://vaishali.nic.in/", "search")))
    assert ev.status.startswith("ok: no official website found (vaishali.nic.in (search) rejected")
    assert ev.website is None and ev.pages == []


def test_a_site_that_never_loaded_is_unavailable_not_missing():
    crawl = crawl_by_site({"https://www.coep.org.in/": "unavailable: HTTP 406"})
    ev = we.collect_website_evidence({}, ["COEP"], crawl=crawl,
                                     candidates=candidates_of(("https://www.coep.org.in/", "wikidata")))
    assert ev.status.startswith("unavailable: coep.org.in (wikidata) unavailable: HTTP 406")


def test_crawler_crash_is_contained():
    crawl = crawl_by_site({"https://a.org/": RuntimeError("boom")})
    ev = we.collect_website_evidence({}, ["X"], crawl=crawl, candidates=candidates_of(("https://a.org/", "osm")))
    assert ev.status.startswith("unavailable") and "RuntimeError: boom" in ev.status


def test_candidate_finder_crash_is_contained():
    def broken(tags, names, notes):
        raise RuntimeError("boom")
        yield
    ev = we.collect_website_evidence({}, ["X"], candidates=broken, crawl=crawl_by_site({}))
    assert ev.status == "unavailable: RuntimeError: boom"


def test_no_candidates_means_no_website():
    ev = we.collect_website_evidence({}, ["X"], candidates=candidates_of(), crawl=crawl_by_site({}))
    assert ev.status == "ok: no official website found (not in OSM, Wikidata or the search results)"
    assert ev.to_dict()["sentences"] == []


def test_failed_searches_mean_unknown_not_missing():
    ev = we.collect_website_evidence({}, ["X"], crawl=crawl_by_site({}), candidates=candidates_of(
        notes_to_add=["search failed: DDGSException", we.NO_SEARCH_WORKED]))
    assert ev.status.startswith("unavailable: search failed")


# ── candidates ──────────────────────────────────────────────────────────
def collect_candidates(tags, names, search=lambda q: [], wikidata=lambda q: None):
    notes = []
    return list(we.website_candidates(tags, names, notes, search=search, wikidata=wikidata)), notes


def test_candidates_come_in_trust_order_without_duplicates():
    cands, _ = collect_candidates(
        {"website": "https://www.rubyhall.com", "wikidata": "Q1"}, ["Ruby Hall Clinic"],
        wikidata=lambda q: "https://rubyhall.com/",                              # same site as OSM's
        search=lambda q: ["https://rubyhallclinic.in/x", "https://www.rubyhall.com/y", "https://rubyhall.org/"])
    assert cands == [("https://www.rubyhall.com/", "osm"), ("https://rubyhallclinic.in/", "search"),
                     ("https://rubyhall.org/", "search")]


def test_search_runs_only_when_needed():
    searched = []
    gen = we.website_candidates({"website": "a-rubyhall.com"}, ["Ruby Hall Clinic"], [],
                                search=lambda q: searched.append(q) or [], wikidata=lambda q: None)
    assert next(gen) == ("https://a-rubyhall.com/", "osm") and searched == []


def test_at_most_three_search_candidates():
    cands, _ = collect_candidates({}, ["Ruby Hall"], search=lambda q: [f"https://rubyhall{i}.com/" for i in range(6)])
    assert len(cands) == we.MAX_SEARCH_CANDIDATES


def test_all_searches_failing_is_flagged():
    def broken(q):
        raise RuntimeError("blocked")
    _, notes = collect_candidates({}, ["Ruby Hall Clinic", "Ruby Hall"], search=broken)
    assert notes[-1] == we.NO_SEARCH_WORKED
    calls = iter([RuntimeError("x"), []])

    def half(q):
        r = next(calls)
        if isinstance(r, Exception):
            raise r
        return r
    _, notes = collect_candidates({}, ["Ruby Hall Clinic", "Ruby Hall"], search=half)
    assert we.NO_SEARCH_WORKED not in notes


# ── the Pune check and retries ──────────────────────────────────────────
def test_search_found_sites_must_mention_pune():
    site = Site({"https://vaishali.nic.in/": page("Vaishali district administration, Hajipur, Bihar.")})
    ev = we.crawl_website("https://vaishali.nic.in/", "search", fetch=site.fetch, robots=site.robots,
                          require_city=True)
    assert ev.status.startswith("rejected: vaishali.nic.in does not mention Pune") and ev.pages == []
    ok = Site({ROOT: page("Ruby Hall Clinic, 40 Sassoon Road, Pune 411001.")})
    assert we.crawl_website(ROOT, "search", fetch=ok.fetch, robots=ok.robots, require_city=True).status.startswith("ok")


class Attempts:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, url, timeout):
        self.calls.append((url, timeout))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return url, outcome


def test_timeout_is_retried_with_a_longer_timeout(monkeypatch):
    attempts = Attempts(we.requests.ConnectTimeout(), "<html>ok</html>")
    monkeypatch.setattr(we, "_get_once", attempts)
    assert we._get_html("https://a.org/") == ("https://a.org/", "<html>ok</html>")
    assert attempts.calls == [("https://a.org/", we.TIMEOUT), ("https://a.org/", we.SLOW_TIMEOUT)]


def test_broken_certificate_is_retried_over_http_never_unverified(monkeypatch):
    attempts = Attempts(we.requests.exceptions.SSLError(), "<html>ok</html>")
    monkeypatch.setattr(we, "_get_once", attempts)
    assert we._get_html("https://www.phoenixmarketcity.com/")[0] == "http://www.phoenixmarketcity.com/"


def test_every_failed_attempt_is_named(monkeypatch):
    monkeypatch.setattr(we, "_get_once", Attempts(we.requests.ReadTimeout(), we.requests.ReadTimeout()))
    with pytest.raises(ValueError, match="^ReadTimeout, then ReadTimeout$"):
        we._get_html("https://a.org/")
    monkeypatch.setattr(we, "_get_once", Attempts(ValueError("HTTP 403")))
    with pytest.raises(ValueError, match="^HTTP 403$"):
        we._get_html("https://a.org/")


def test_browser_like_accept_headers_are_sent(monkeypatch):
    seen = {}

    class R:
        status_code, headers, encoding, url = 200, {"Content-Type": "text/html"}, "utf-8", "https://a.org/"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_content(self, n):
            yield b"<html></html>"

    monkeypatch.setattr(we.requests, "get", lambda url, headers, **k: seen.update(headers) or R())
    we._get_once("https://a.org/", 5)
    assert seen["User-Agent"] == we.USER_AGENT and seen["Accept"].startswith("text/html")


# ── stricter flags and link choice ──────────────────────────────────────
@pytest.mark.parametrize("sentence, flagged", [
    ("Restrooms for differently abled", True),
    ("Wheelchairs are available at the main entrance.", True),
    ("Lifts connect all floors.", True),
    ("Accessible toilets on every floor.", True),
    ("West Block Basement Parking", False),
    ("Notice - Hall Ticket PG and Fourth Year - Signed + ERP Steps", False),
    ("Good parking space and surprisingly cheap.", False),
    ("The mall is easily accessible by road.", False),
])
def test_accessibility_flag_is_specific(sentence, flagged):
    assert bool(we.ACCESS_WORDS.search(sentence)) is flagged


def test_product_people_and_news_pages_are_never_followed():
    html = ('<a href="/brands/gap">GAP Ground Floor visit</a><a href="/urology-coe/">Patient services</a>'
            '<a href="/news/lift-inauguration">New lift</a><a href="/facilities">Facilities</a>')
    links = we.ranked_links(soup(html), "https://www.amanoramall.com/", "amanoramall.com")
    assert links == ["https://www.amanoramall.com/facilities"]


def test_banners_and_vector_graphics_are_not_photos():
    html = '<img src="/x/New-BannerNew34.jpg"><img src="/x/Vector-Smart-Object.png"><img src="/x/lobby.jpg">'
    assert [p.url for p in we.page_photos(soup(html), "https://a.org/")] == ["https://a.org/x/lobby.jpg"]


def test_directory_subdomains_carrying_the_name_are_still_rejected():
    results = ["https://rubyhall.sulekha.com/pune", "https://www.rubyhall.com/"]
    url, via, _ = we.find_website({}, ["Ruby Hall Clinic"], search=lambda q: results)
    assert url == "https://www.rubyhall.com/"


def test_subpages_that_redirect_off_site_are_not_read():
    site = Site({ROOT: page("Home page of the hospital in Pune city.", LINKS),
                 ROOT + "accessibility": ("https://www.facebook.com/rubyhall", page("Off-site text about ramps here.")),
                 ROOT + "facilities": page("Lifts connect all floors of the building.")})
    ev = we.crawl_website(ROOT, "osm", fetch=site.fetch, robots=site.robots)
    assert "https://www.facebook.com/rubyhall" not in ev.pages
    assert not any("Off-site" in s.text for s in ev.sentences)


def site_with(*texts):
    return we.WebsiteEvidence(website="https://a.org/", found_via="osm", status="ok (read)",
                              sentences=[we.Sentence(text=t, url="https://a.org/", mentions_access=False) for t in texts])


def test_a_site_that_never_names_the_place_is_not_its_site():
    hijacked = site_with(*[f"SOMATOTO memberikan kesan platform yang tertata {i}." for i in range(6)])
    real = site_with(*[f"Filler sentence number {i}." for i in range(6)], "Welcome to RELA Institute, Chromepet.")
    assert not we.names_the_place(hijacked, ["RELA INSTITUTE - RUBY HALL CLINIC"])
    assert we.names_the_place(real, ["RELA INSTITUTE - RUBY HALL CLINIC"])
    assert we.names_the_place(site_with("Almost nothing here."), ["RELA Institute"])   # too little text to judge

    ev = we.collect_website_evidence({}, ["RELA Institute"], candidates=candidates_of(("https://a.org/", "osm")),
                                     crawl=lambda website, via, require_city=False: hijacked)
    assert ev.website is None and "a.org (osm) rejected: a.org never names the place" in ev.status
