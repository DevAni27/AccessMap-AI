"""
Official-website evidence (Step 1c).

Wikimedia photos of Indian places mostly show name boards; the places' own
websites often have "facilities" pages that describe and photograph lifts,
ramps, entrances and washrooms. This module finds a place's official site
and reads a handful of its most relevant pages.

    find_website(...)  -> where the site is, and how we know
    crawl_website(...) -> sentences (each with its page URL) and photos
                          (each with its alt text and page URL)

Rules:
  * Finding the site, most trustworthy first: the website OpenStreetMap
    lists for the object, then the one Wikidata lists (P856), then a search
    result whose domain clearly carries the place's name. Directories,
    review portals and social networks are never taken for the official site.
  * Polite crawling: robots.txt is respected, one request per second per
    run, HTML only, size-capped, at most MAX_PAGES pages on the same site.
  * Nothing is judged here. Every sentence is kept (the text classifier
    decides later); `mentions_access` only flags sentences with an
    accessibility word, for the coverage report.

No database access, no LLM.
"""

import re
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from app.http_utils import USER_AGENT, Throttle

MAX_PAGES = 8                   # homepage included
MAX_HTML_BYTES = 3_000_000
TIMEOUT = 15
MAX_SENTENCES = 400
MAX_IMAGES = 40
MIN_SENTENCE_CHARS = 25
MAX_SENTENCE_CHARS = 400
ROBOTS_AGENT = "AccessMapAI"

site_throttle = Throttle(1.0)
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
OSM_WEBSITE_KEYS = ("website", "contact:website", "url", "operator:website", "brand:website")

# Sites that are about many places: never "the official website" of one.
NOT_OFFICIAL = {
    "justdial.com", "practo.com", "lybrate.com", "zomato.com", "swiggy.com", "magicpin.in",
    "tripadvisor.com", "tripadvisor.in", "booking.com", "makemytrip.com", "goibibo.com",
    "wikipedia.org", "wikimedia.org", "wikidata.org", "google.com", "facebook.com",
    "instagram.com", "twitter.com", "x.com", "linkedin.com", "youtube.com", "sulekha.com",
    "indiamart.com", "eazydiner.com", "dineout.co.in", "shiksha.com", "collegedunia.com",
    "careers360.com", "getmyuni.com", "holidify.com", "thrillophilia.com", "yelp.com",
    "foursquare.com", "mapcarta.com", "wikiwand.com", "quora.com", "reddit.com",
}

# Words that make a link worth following (in its URL or its text).
LINK_KEYWORDS = {
    "accessibility": 5, "accessible": 5, "disabled": 5, "wheelchair": 5, "divyang": 5,
    "facilities": 4, "facility": 4, "amenities": 4, "amenity": 4, "infrastructure": 4,
    "visit": 3, "visitor": 3, "visitors": 3, "plan": 1, "campus": 3, "parking": 3,
    "services": 2, "patient": 2, "patients": 2, "guide": 2, "directions": 2,
    "about": 1, "contact": 1, "gallery": 2, "tour": 2,
}
# Paths that are never about the building: the first run spent its page
# budget on Amanora's brand pages and Jehangir's medical departments.
SKIP_PATH_WORDS = {
    "brand", "brands", "store", "stores", "shop", "product", "products", "offer", "offers", "blog", "blogs",
    "news", "event", "events", "career", "careers", "job", "jobs", "doctor", "doctors", "speciality",
    "specialities", "specialty", "department", "departments", "coe", "admission", "admissions", "result",
    "results", "notice", "notices", "tender", "tenders", "recruitment", "minutes", "iqac", "naac", "nirf",
}
SKIP_LINK = re.compile(r"\.(pdf|jpe?g|png|gif|webp|svg|zip|docx?|xlsx?|pptx?|mp4|mp3)$|^(mailto|tel|javascript):",
                       re.IGNORECASE)

# Only words that are about accessibility in themselves. "Parking", "steps"
# and plain "accessible" were dropped after the first run flagged "West Block
# Basement Parking", "ERP Steps" and "easily accessible by road".
ACCESS_WORDS = re.compile(
    r"\b(wheel ?chairs?|ramps?|lifts?|elevators?|disabled|disability|disabilities|divyang(jan)?|"
    r"handicap(ped)?|differently[- ]abled|specially[- ]abled|physically (challenged|handicapped)|"
    r"step[- ]free|barrier[- ]free|handrails?|grab ?bars?|braille|tactile|"
    r"accessible (toilets?|washrooms?|restrooms?|entrances?|parking|routes?|seating)|"
    r"wheelchair[- ]accessible|stairs only|only stairs)\b",
    re.IGNORECASE,
)
SKIP_IMAGE = re.compile(r"logo|icon|sprite|favicon|placeholder|spinner|loader|blank|pixel|badge|arrow|"
                        r"social|whatsapp|facebook|twitter|instagram|youtube|linkedin|banner|slider|flyer|"
                        r"poster|offer|vector|thumb", re.IGNORECASE)
IMAGE_EXT = re.compile(r"\.(jpe?g|png|webp)(\?|$)", re.IGNORECASE)
MIN_IMAGE_SIDE = 200


# ── data ──────────────────────────────────────────────────────────────────
@dataclass
class Sentence:
    text: str
    url: str
    mentions_access: bool


@dataclass
class Photo:
    url: str
    alt: str
    page: str


@dataclass
class WebsiteEvidence:
    website: str | None
    found_via: str                       # "osm" | "wikidata" | "search" | "none"
    pages: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)      # "url: reason"
    sentences: list[Sentence] = field(default_factory=list)
    photos: list[Photo] = field(default_factory=list)
    status: str = ""

    def to_dict(self) -> dict:
        return {
            "website": self.website, "found_via": self.found_via, "status": self.status,
            "pages": self.pages, "skipped": self.skipped,
            "sentences": [s.__dict__ for s in self.sentences],
            "photos": [p.__dict__ for p in self.photos],
        }


# ── URLs and domains ──────────────────────────────────────────────────────
def normalise_url(url: str) -> str | None:
    url = (url or "").strip().split(";")[0].strip()
    if not url:
        return None
    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "https://" + url
    parts = urlsplit(url)
    if not parts.netloc or "." not in parts.netloc:
        return None
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path or "/", parts.query, ""))


def site_key(url: str) -> str:
    """Host without "www." — pages of one site share it."""
    host = urlsplit(url).netloc.lower().split(":")[0]
    return host[4:] if host.startswith("www.") else host


def is_directory_site(url: str) -> bool:
    host = site_key(url)
    return any(host == d or host.endswith("." + d) for d in NOT_OFFICIAL)


def _name_tokens(name: str) -> list[str]:
    generic = {"pune", "the", "and", "of", "hospital", "clinic", "mall", "college", "university",
               "restaurant", "cafe", "museum", "institute", "centre", "center", "road", "city"}
    return [t for t in re.findall(r"[a-z0-9]+", name.lower()) if len(t) >= 3 and t not in generic]


def domain_matches_name(url: str, names: list[str]) -> bool:
    """rubyhall.com for "Ruby Hall Clinic"; coep.org.in for "COEP"; not
    a random site that happens to contain "hall"."""
    label = site_key(url).split(".")[0].replace("-", "")
    for name in names:
        tokens = _name_tokens(name)
        if not tokens:
            continue
        joined = "".join(tokens)
        if len(joined) >= 4 and (joined in label or label in joined and len(label) >= 5):
            return True
        if any(len(t) >= 6 and t in label for t in tokens):
            return True
        words = re.findall(r"[a-z0-9]+", name.lower())
        for initials in ("".join(w[0] for w in words),                                   # COEP
                         "".join(w[0] for w in words if w not in {"of", "the", "and"})):  # SIMS
            if len(initials) >= 3 and label == initials:
                return True
    return False


# ── finding the site ──────────────────────────────────────────────────────
def _wikidata_website(qid: str) -> str | None:
    site_throttle.wait()
    r = requests.get(WIKIDATA_API, params={"action": "wbgetclaims", "entity": qid, "property": "P856",
                                           "format": "json"},
                     headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
    r.raise_for_status()
    for claim in r.json().get("claims", {}).get("P856", []):
        value = claim.get("mainsnak", {}).get("datavalue", {}).get("value")
        if isinstance(value, str):
            return value
    return None


def _search_results(query: str) -> list[str]:
    from app.search import search_text
    return [r.get("href", "") for r in search_text(query, max_results=10).results]


MAX_SEARCH_CANDIDATES = 3
NO_SEARCH_WORKED = "no web search worked, so a website may exist"


def website_candidates(osm_tags: dict, names: list[str], notes: list[str], search=_search_results,
                       wikidata=_wikidata_website):
    """Yields (website, found_via), most trustworthy first. Lazy: the web
    search only runs if the OSM / Wikidata sites were absent or unusable.
    Problems are appended to `notes`."""
    seen: set[str] = set()
    for key in OSM_WEBSITE_KEYS:
        url = normalise_url(osm_tags.get(key, ""))
        if url and is_directory_site(url):
            notes.append(f"OSM {key} is a directory site: {url}")
        elif url and site_key(url) not in seen:
            seen.add(site_key(url))
            yield url, "osm"
            break

    qid = osm_tags.get("wikidata", "")
    if re.fullmatch(r"Q\d+", qid or ""):
        try:
            url = normalise_url(wikidata(qid) or "")
            if url and not is_directory_site(url):
                if site_key(url) not in seen:
                    seen.add(site_key(url))
                    yield url, "wikidata"
            else:
                notes.append(f"Wikidata {qid} lists no usable website")
        except Exception as e:
            notes.append(f"Wikidata lookup failed: {type(e).__name__}")

    found = 0
    searches = failures = 0
    for name in names[:2]:
        searches += 1
        try:
            results = search(f"{name} Pune official website")
        except Exception as e:
            failures += 1
            notes.append(f"search failed: {type(e).__name__}")
            if failures == searches == len(names[:2]):
                notes.append(NO_SEARCH_WORKED)
            continue
        for href in results:
            url = normalise_url(href)
            if url and not is_directory_site(url) and domain_matches_name(url, names) and site_key(url) not in seen:
                seen.add(site_key(url))
                found += 1
                yield urlunsplit((urlsplit(url).scheme, urlsplit(url).netloc, "/", "", "")), "search"
                if found >= MAX_SEARCH_CANDIDATES:
                    return


def find_website(osm_tags: dict, names: list[str], search=_search_results,
                 wikidata=_wikidata_website) -> tuple[str | None, str, list[str]]:
    """The most trustworthy candidate: (website, found_via, notes)."""
    notes: list[str] = []
    for url, via in website_candidates(osm_tags, names, notes, search, wikidata):
        return url, via, notes
    return None, "none", notes


# ── fetching ──────────────────────────────────────────────────────────────
# What a browser sends; some servers answer 406 Not Acceptable without it.
# The User-Agent stays ours: we say who we are.
REQUEST_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-IN,en;q=0.9",
}
SLOW_TIMEOUT = 30


def _get_once(url: str, timeout: float) -> tuple[str, str]:
    site_throttle.wait()
    with requests.get(url, headers=REQUEST_HEADERS, timeout=timeout, stream=True, allow_redirects=True) as r:
        if r.status_code >= 400:
            raise ValueError(f"HTTP {r.status_code}")
        ctype = r.headers.get("Content-Type", "")
        if "html" not in ctype.lower():
            raise ValueError(f"not HTML ({ctype.split(';')[0] or 'unknown type'})")
        chunks, size = [], 0
        for chunk in r.iter_content(65536):
            size += len(chunk)
            if size > MAX_HTML_BYTES:
                raise ValueError("page too large")
            chunks.append(chunk)
        encoding = r.encoding or "utf-8"
        return r.url, b"".join(chunks).decode(encoding, errors="replace")


def _get_html(url: str) -> tuple[str, str]:
    """(final url, html). One retry for the two transient failures seen on
    the benchmark sites: a timeout (retried with a longer timeout) and a
    broken HTTPS certificate (retried over plain http; certificate checks are
    never switched off). Raises ValueError naming every attempt."""
    attempts = [(url, TIMEOUT)]
    reasons: list[str] = []
    while attempts:
        target, timeout = attempts.pop(0)
        try:
            return _get_once(target, timeout)
        except requests.exceptions.SSLError:
            reasons.append("SSLError")
            if target.startswith("https://"):
                attempts.append(("http://" + target[len("https://"):], TIMEOUT))
        except requests.Timeout as e:
            reasons.append(type(e).__name__)
            if timeout < SLOW_TIMEOUT:
                attempts.append((target, SLOW_TIMEOUT))
        except requests.RequestException as e:
            reasons.append(type(e).__name__)
        except ValueError as e:
            reasons.append(str(e))
    raise ValueError(", then ".join(reasons))


def _robots(root: str) -> RobotFileParser | None:
    """Parsed robots.txt, or None when there is none (everything allowed)."""
    parser = RobotFileParser()
    site_throttle.wait()
    try:
        r = requests.get(urljoin(root, "/robots.txt"), headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
    except requests.RequestException:
        return None
    if r.status_code >= 400 or "html" in r.headers.get("Content-Type", "").lower():
        return None
    parser.parse(r.text.splitlines())
    return parser


# ── parsing ───────────────────────────────────────────────────────────────
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def page_sentences(soup: BeautifulSoup) -> list[str]:
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "form"]):
        tag.decompose()
    sentences: list[str] = []
    for block in soup.get_text("\n").split("\n"):
        block = " ".join(block.split())
        if len(block) < MIN_SENTENCE_CHARS:
            continue
        for s in _SENTENCE_END.split(block):
            s = s.strip()
            if MIN_SENTENCE_CHARS <= len(s) <= MAX_SENTENCE_CHARS:
                sentences.append(s)
    return sentences


def _too_small(img) -> bool:
    for attr in ("width", "height"):
        value = str(img.get(attr) or "").strip().rstrip("px")
        if value.isdigit() and int(value) < MIN_IMAGE_SIDE:
            return True
    return False


def page_photos(soup: BeautifulSoup, page_url: str) -> list[Photo]:
    photos: list[Photo] = []
    for img in soup.find_all("img"):
        src = img.get("data-src") or img.get("data-lazy-src") or img.get("src") or ""
        if not src and img.get("srcset"):
            src = img["srcset"].split(",")[-1].strip().split(" ")[0]
        if not src or src.startswith("data:"):
            continue
        url = urljoin(page_url, src)
        alt = " ".join(str(img.get("alt") or "").split())[:200]
        if not IMAGE_EXT.search(url) or SKIP_IMAGE.search(url) or SKIP_IMAGE.search(alt) or _too_small(img):
            continue
        photos.append(Photo(url=url, alt=alt, page=page_url))
    og = soup.find("meta", property="og:image")
    if og and og.get("content") and IMAGE_EXT.search(og["content"]) and not SKIP_IMAGE.search(og["content"]):
        photos.append(Photo(url=urljoin(page_url, og["content"]), alt="(page preview image)", page=page_url))
    return photos


def link_score(url: str, text: str) -> int:
    words = re.findall(r"[a-z]+", (urlsplit(url).path + " " + text).lower())
    return sum(LINK_KEYWORDS.get(w, 0) for w in set(words))


def ranked_links(soup: BeautifulSoup, page_url: str, site: str) -> list[str]:
    scored: dict[str, int] = {}
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if SKIP_LINK.search(href) or href.startswith("#"):
            continue
        url = urljoin(page_url, href).split("#")[0]
        if not url.startswith("http") or site_key(url) != site:
            continue
        if set(re.findall(r"[a-z]+", urlsplit(url).path.lower())) & SKIP_PATH_WORDS:
            continue
        score = link_score(url, a.get_text(" "))
        if score > 0:
            scored[url] = max(score, scored.get(url, 0))
    return [u for u, _ in sorted(scored.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))]


# ── crawling ──────────────────────────────────────────────────────────────
CITY_WORDS = ("pune", "poona")


def crawl_website(website: str, found_via: str, fetch=_get_html, robots=_robots,
                  require_city: bool = False) -> WebsiteEvidence:
    """Read the site. With `require_city` (sites found by web search) the home
    page must mention Pune, otherwise the site is "rejected": a name match
    alone found vaishali.nic.in, the government site of a district in Bihar."""
    ev = WebsiteEvidence(website=website, found_via=found_via)
    root = urlunsplit((urlsplit(website).scheme, urlsplit(website).netloc, "/", "", ""))
    rules = robots(root)

    def allowed(url: str) -> bool:
        return rules is None or rules.can_fetch(ROBOTS_AGENT, url)

    if not allowed(website):
        ev.status = f"website {site_key(website)}: robots.txt does not allow us to read it"
        return ev
    try:
        final_url, html = fetch(website)
    except ValueError as e:
        ev.status = f"unavailable: website {site_key(website)} did not load ({e})"
        return ev

    site = site_key(final_url)          # follow a redirect to the real domain
    seen_sentences: set[str] = set()
    seen_photos: set[str] = set()

    def absorb(page_url: str, soup: BeautifulSoup) -> None:
        ev.pages.append(page_url)
        for p in page_photos(soup, page_url):
            if p.url not in seen_photos and len(ev.photos) < MAX_IMAGES:
                seen_photos.add(p.url)
                ev.photos.append(p)
        for s in page_sentences(soup):
            key = s.casefold()
            if key not in seen_sentences and len(ev.sentences) < MAX_SENTENCES:
                seen_sentences.add(key)
                ev.sentences.append(Sentence(text=s, url=page_url, mentions_access=bool(ACCESS_WORDS.search(s))))

    home = BeautifulSoup(html, "html.parser")
    if require_city and not any(w in home.get_text(" ").lower() for w in CITY_WORDS):
        ev.status = f"rejected: {site} does not mention Pune, so it is probably another place's site"
        return ev
    links = ranked_links(home, final_url, site)
    absorb(final_url, home)

    for url in links:
        if len(ev.pages) >= MAX_PAGES:
            break
        if url in ev.pages:
            continue
        if not allowed(url):
            ev.skipped.append(f"{url}: robots.txt")
            continue
        try:
            page_url, page_html = fetch(url)
        except ValueError as e:
            ev.skipped.append(f"{url}: {e}")
            continue
        if site_key(page_url) != site or page_url in ev.pages:
            continue
        absorb(page_url, BeautifulSoup(page_html, "html.parser"))

    flagged = sum(s.mentions_access for s in ev.sentences)
    ev.status = (f"ok (website {site} via {found_via}: {len(ev.pages)} pages, {len(ev.sentences)} sentences, "
                 f"{flagged} mention accessibility, {len(ev.photos)} photos)")
    return ev


MIN_SENTENCES_TO_JUDGE = 5     # a site this talkative must name the place somewhere


def names_the_place(ev: "WebsiteEvidence", names: list[str]) -> bool:
    """Does any sentence of the site use a distinctive word of the place's
    name? An OSM website link can outlive its owner: rela-institute's domain
    now serves an Indonesian gambling page. Sites with almost no text are
    given the benefit of the doubt (nothing there can mislead the text model)."""
    tokens = {t for name in names for t in _name_tokens(name)}
    if not tokens or len(ev.sentences) < MIN_SENTENCES_TO_JUDGE:
        return True
    return any(tokens & set(re.findall(r"[a-z0-9]+", s.text.lower())) for s in ev.sentences)


def collect_website_evidence(osm_tags: dict, names: list[str], candidates=website_candidates,
                             crawl=crawl_website) -> WebsiteEvidence:
    """Find the official site and read it, trying the next candidate when one
    does not load or is rejected. Never raises.

    Status: "ok (...)" when a site was read; "unavailable: ..." when a site
    exists but could not be read (worth retrying later); "ok: no official
    website found (...)" when there is none, or only rejected ones."""
    notes: list[str] = []
    failed_to_load = False
    try:
        for website, via in candidates(osm_tags, names, notes):
            try:
                ev = crawl(website, via, require_city=(via == "search"))
            except Exception as e:
                ev = WebsiteEvidence(website=website, found_via=via, status=f"unavailable: {type(e).__name__}: {e}")
            if ev.status.startswith("ok") and not names_the_place(ev, names):
                ev = WebsiteEvidence(website=website, found_via=via,
                                     status=f"rejected: {site_key(website)} never names the place "
                                            f"({len(ev.sentences)} sentences read), so it is not its site")
            if ev.status.startswith("ok"):
                ev.skipped = [f"tried first: {n}" for n in notes] + ev.skipped
                return ev
            failed_to_load |= ev.status.startswith("unavailable")
            notes.append(f"{site_key(website)} ({via}) {ev.status}")
    except Exception as e:
        notes.append(f"{type(e).__name__}: {e}")
        failed_to_load = True
    failed_to_load |= NO_SEARCH_WORKED in notes
    why = "; ".join(notes) if notes else "not in OSM, Wikidata or the search results"
    if failed_to_load:
        return WebsiteEvidence(website=None, found_via="none", status=f"unavailable: {why}")
    return WebsiteEvidence(website=None, found_via="none", status=f"ok: no official website found ({why})")
