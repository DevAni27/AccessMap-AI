"""
Web Evidence Retrieval Agent.

Gathers accessibility evidence for a resolved location from three free
sources:
  1. OSM tags        — Nominatim lookup of the place's own OSM object
  2. text_snippets   — ddgs (DuckDuckGo search, no API key)
  3. image_urls      — Wikimedia Commons (no API key)

All three are best-effort: a failure in one source degrades that source's
output to empty, it never crashes the whole agent. Missing evidence is
shown honestly as missing — we never fabricate tags, snippets, or images
to fill a gap.

What changed after the Phoenix / Ruby Hall investigation (Nov 2026):
  * Every source reports a status. "ok" (even when nothing relevant was
    found: that is a finding) is kept apart from "unavailable: <why>" (the
    source failed). The pipeline warns on the latter and never caches it.
  * Tags are looked up by the object's OSM id, not by coordinates: the
    object at a place's coordinates can be a different one (a metro
    station beside a hospital).
  * The web search is intermittent (about half of the queries tried in
    testing returned "No results found" at random), so it makes several
    attempts with different phrasings, and under the place's alternative
    names from OSM (e.g. "Phoenix Avenue of Stars" / "Phoenix Marketcity").
  * Relevance is judged on title + snippet + URL, and a result must
    mention Pune: chains such as Phoenix Marketcity exist in many cities.
"""

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlsplit

import requests

from app.agents.contracts import EvidenceSentence, OSMTag, WebEvidenceInput, WebEvidenceOutput
from app.http_utils import USER_AGENT, nominatim_throttle
from app.search import ddgs_throttle, search_text  # noqa: F401  (ddgs_throttle re-exported for scripts/tests)

NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
NOMINATIM_LOOKUP_URL = "https://nominatim.openstreetmap.org/lookup"
WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"

ACCESSIBILITY_TAG_KEYS = {
    "wheelchair", "ramp", "ramp:wheelchair", "toilets:wheelchair",
    "entrance", "automatic_door", "step_count", "kerb",
    "tactile_paving", "handrail", "door:width",
}

# Nominatim's 1 req/sec limit is enforced by the shared nominatim_throttle
# (app/http_utils.py). Web search (Serper, or ddgs spaced 2 s apart, with a
# disk cache) lives in app/search.py.

PROJECT_CITY = "pune"
MAX_SNIPPETS = 3            # snippets kept per location
MAX_SOURCE_URLS = 6         # relevant result pages remembered for reading in full
MAX_SEARCH_ATTEMPTS = 6     # ddgs calls per location, across names and phrasings
MAX_ALT_NAMES = 2

# Plain wordings, no quotes or OR groups. The city is always included
# because many places are chains (Phoenix Marketcity: Pune, Mumbai, Chennai...).
QUERY_TEMPLATES = (
    "{name} Pune wheelchair accessible",
    "{name} Pune accessibility ramp lift disabled facilities",
    "{name} Pune wheelchair accessibility",
    "{name} Pune facilities for disabled visitors",
    "{name} Pune wheelchair ramp lift",
)
MIN_WORKING_SEARCHES = 2    # searches that must return results before "nothing relevant" is believed
MAX_IMAGES = 5

# "accessible"/"accessibility" alone are deliberately NOT keywords: far too
# ambiguous ("easy accessibility for shoppers"). These are specific.
ACCESSIBILITY_KEYWORDS = {
    "wheelchair", "ramp", "ramps", "disabled", "disability",
    "handicap", "handicapped", "braille", "tactile paving",
    "step-free", "step free", "differently abled",
    "physically challenged", "kerb",
}
_KEYWORD_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(k) for k in sorted(ACCESSIBILITY_KEYWORDS, key=len, reverse=True)) + r")\b"
)

# Words that don't identify a place on their own ("City Hospital", "Pune").
GENERIC_NAME_WORDS = {
    "pune", "hospital", "clinic", "mall", "centre", "center", "road", "city", "restaurant",
    "college", "university", "cafe", "hotel", "museum", "park", "fort", "temple",
}


# ── OSM tags ───────────────────────────────────────────────────────────────

def _reverse_geocode_tags(latitude: float, longitude: float) -> dict:
    """Tags of whatever object is at these coordinates. Only a fallback for
    places with no stored OSM id: it can return a neighbouring object."""
    nominatim_throttle.wait()
    response = requests.get(
        NOMINATIM_REVERSE_URL,
        params={"lat": latitude, "lon": longitude, "format": "jsonv2", "extratags": 1},
        headers={"User-Agent": USER_AGENT},
        timeout=10,
    )
    response.raise_for_status()
    return response.json().get("extratags", {}) or {}


def _lookup_object(osm_ref: str) -> dict | None:
    """Nominatim's record of one specific OSM object (tags + all its names),
    or None if Nominatim does not know it."""
    nominatim_throttle.wait()
    response = requests.get(
        NOMINATIM_LOOKUP_URL,
        params={"osm_ids": osm_ref, "format": "jsonv2", "extratags": 1, "namedetails": 1},
        headers={"User-Agent": USER_AGENT},
        timeout=10,
    )
    response.raise_for_status()
    rows = response.json()
    return rows[0] if rows else None


def lookup_object(osm_ref: str) -> dict | None:
    """Public wrapper (the seed scripts use it): Nominatim's record of one OSM object."""
    return _lookup_object(osm_ref)


def _clean_name(name: str) -> str:
    """Drop the city word: our queries add it themselves."""
    return " ".join(re.sub(r"\bpune\b", " ", name, flags=re.IGNORECASE).split())


def _alternative_names(namedetails: dict, primary: str) -> list[str]:
    """Other names OSM knows the place by (alt_name, old_name, ...), e.g. the
    former name "Phoenix Marketcity" of "Phoenix Avenue of Stars"."""
    seen = {_clean_name(primary).casefold()}
    names: list[str] = []
    for key in ("name", "alt_name", "old_name", "short_name", "official_name", "name:en"):
        for raw in str(namedetails.get(key) or "").split(";"):
            name = _clean_name(raw.strip())
            if len(name) >= 4 and name.casefold() not in seen:
                seen.add(name.casefold())
                names.append(name)
    return names[:MAX_ALT_NAMES]


def _osm_tags(tags: dict) -> list[OSMTag]:
    return [OSMTag(key=key, value=tags[key]) for key in sorted(ACCESSIBILITY_TAG_KEYS) if key in tags]


# ── web text ───────────────────────────────────────────────────────────────

def _ddgs_text(query: str, max_results: int) -> list[dict]:
    """One web search (Serper or ddgs, cached: app/search.py). Raises when no provider answers."""
    return search_text(query, max_results).results


def _is_about_place(text: str, names: list[str]) -> bool:
    """`text` (already lowercase: title + snippet + URL) must mention the
    city AND the place: at least two distinctive words of one of its names
    (one if the name has only one). Chains in other cities fail the city test."""
    if PROJECT_CITY not in text:
        return False
    for name in names:
        words = re.findall(r"[a-z0-9]+", name.lower())
        distinctive = [w for w in words if len(w) > 3 and w not in GENERIC_NAME_WORDS]
        if distinctive:
            if sum(w in text for w in distinctive) >= min(2, len(distinctive)):
                return True
        elif words and " ".join(words) in text:
            return True
    return False


def _is_relevant(result: dict, names: list[str]) -> bool:
    title, body, href = (result.get(k) or "" for k in ("title", "body", "href"))
    if not body:
        return False
    content = f"{title} {body}".lower()
    return bool(_KEYWORD_RE.search(content)) and _is_about_place(f"{content} {href.lower()}", names)


def _is_about_this_location(snippet: str, location_name: str) -> bool:
    """Kept for the debug script: the place test applied to one snippet."""
    return _is_about_place(snippet.lower(), [location_name])


def _snippet_text(result: dict) -> str:
    title, body = (result.get("title") or "").strip(), result["body"].strip()
    return body if not title or title.lower() in body.lower() else f"{title} — {body}"


def search_text_snippets(names: list[str], max_results: int = 5,
                         max_attempts: int = MAX_SEARCH_ATTEMPTS) -> tuple[list[str], str]:
    snippets, _urls, status = search_text_results(names, max_results, max_attempts)
    return snippets, status


def search_text_results(names: list[str], max_results: int = 5,
                        max_attempts: int = MAX_SEARCH_ATTEMPTS) -> tuple[list[str], list[str], str]:
    """Search the web for accessibility mentions of the place, under each of
    its names and several wordings, until MAX_SNIPPETS relevant ones are
    found or the attempts run out. Returns (snippets, status):

      "ok"                          found relevant snippets
      "ok: nothing relevant ..."    at least MIN_WORKING_SEARCHES searches
                                    returned results but none mentioned
                                    accessibility at this place (a finding)
      "unavailable: ..."            too few searches returned anything, so
                                    the search itself probably failed
    """
    attempts = [(name, template) for template in QUERY_TEMPLATES for name in names][:max_attempts]
    kept: list[str] = []
    urls: list[str] = []
    raw_total = made = worked = 0
    last_error = "no results"

    for name, template in attempts:
        if len(kept) >= MAX_SNIPPETS:
            break
        made += 1
        try:
            results = _ddgs_text(template.format(name=name), max_results)
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            print(f"[web_evidence] search attempt {made} failed: {last_error}")
            continue
        raw_total += len(results)
        worked += bool(results)
        for result in results:
            if _is_relevant(result, names):
                snippet = _snippet_text(result)
                if snippet not in kept:
                    kept.append(snippet)
                href = (result.get("href") or "").strip()
                if href.startswith("http") and href not in urls and len(urls) < MAX_SOURCE_URLS:
                    urls.append(href)

    kept = kept[:MAX_SNIPPETS]
    if kept:
        return kept, urls, "ok"
    if worked >= min(MIN_WORKING_SEARCHES, len(attempts)):
        return [], urls, f"ok: nothing relevant in {raw_total} results from {worked} working search(es)"
    return [], urls, (f"unavailable: only {worked} of {made} search attempt(s) returned results "
                      f"(last error: {last_error}), too few to conclude there is nothing")


# ── images ─────────────────────────────────────────────────────────────────

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
# Words in a file name that mark a picture as useless for judging a place's
# accessibility (or as a different object that merely shares its name).
IMAGE_NAME_BLOCKLIST = {
    "metro", "station", "logo", "logos", "inauguration", "minister", "map", "poster",
    "flag", "signature", "portrait", "banner",
}


def _is_usable_image(url: str, names: list[str] | None = None) -> bool:
    """A raster photo whose file name is not on the blocklist. With `names`
    (name-search results) the file name must also contain a distinctive word
    of one of them: Commons' full-text search matches loosely."""
    filename = url.split("?")[0].rsplit("/", 1)[-1].lower()
    if not filename.endswith(IMAGE_EXTENSIONS):
        return False
    words = set(re.findall(r"[a-z0-9]+", filename))
    if words & IMAGE_NAME_BLOCKLIST:
        return False
    if names is None:
        return True
    for name in names:
        distinctive = [w for w in re.findall(r"[a-z0-9]+", name.lower())
                       if len(w) > 3 and w not in GENERIC_NAME_WORDS]
        if any(w in filename for w in distinctive):
            return True
    return False


# Where a photo was taken decides whether it can show the place. The first
# benchmark run found name-search photos of a Berlin bakery for German Bakery,
# malls in Macau for Seasons Mall and the Vaishali Express train for Vaishali.
#
# The second run showed that "within 100 m" is too loose on a busy street:
# for Vaishali (a restaurant on FC Road) it took photos of the neighbouring
# society and shops, for German Bakery the hotel next door; and a loose name
# match took AISSMS / Bharati Vidyapeeth "College of Engineering, Pune" for COEP.
# So: a photo counts if it was taken INSIDE the place (its OSM outline, plus
# a small margin), or within POINT_RADIUS_M of a place mapped as a single
# point; anything else needs the place's name in the file name, as a name of
# its own (not the tail of a longer name).
EDGE_MARGIN_M = 25          # around the OSM outline: entrance, gate, kerb
POINT_RADIUS_M = 40         # places mapped as a point (shops, cafes)
GEO_RADIUS_M = 300          # beyond the outline/point: only with the place's name in the file name
MAX_GEO_RADIUS_M = 2000     # search radius cap for very large places (a university campus)
NAME_SEARCH_MAX_KM = 2.0    # a name-search photo geotagged farther away is another place
CITY_WORDS = ("pune", "poona")
# Words that may stand right before a place's name in a file name without
# making it a different place ("Steam Technology Centre at College of Engineering").
NAME_LEAD_INS = {"at", "of", "in", "near", "inside", "outside", "the", "from", "to", "and", "view", "front",
                 "entrance", "main", "new", "old", "cafe", "coffee", "hotel", "restaurant", "gate"}


@dataclass
class CommonsFile:
    url: str
    title: str
    lat: float | None = None
    lon: float | None = None


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres (haversine)."""
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _commons_files(params: dict) -> list[CommonsFile]:
    """Files (with their geotag, if any) from one Commons API query."""
    response = requests.get(
        WIKIMEDIA_API_URL,
        params={"action": "query", "format": "json", "prop": "imageinfo|coordinates",
                "iiprop": "url", **params},
        headers={"User-Agent": USER_AGENT},
        timeout=10,
    )
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", {})
    files = []
    for page in sorted(pages.values(), key=lambda p: p.get("index", 0)):
        imageinfo = page.get("imageinfo", [])
        if not (imageinfo and imageinfo[0].get("url")):
            continue
        coords = (page.get("coordinates") or [{}])[0]
        files.append(CommonsFile(
            # drop the tracking parameters Commons appends (?utm_source=...)
            url=imageinfo[0]["url"].split("?", 1)[0],
            title=page.get("title", ""),
            lat=coords.get("lat"), lon=coords.get("lon"),
        ))
    return files


def _commons_query(params: dict) -> list[str]:
    return [f.url for f in _commons_files(params)]


def _search_commons_files(location_name: str, max_results: int = 10) -> list[CommonsFile]:
    """Files found by searching Commons' File: namespace for the name. Loose:
    the caller keeps only those that are provably in Pune. Raises on failure."""
    return _commons_files({
        "generator": "search", "gsrsearch": location_name,
        "gsrnamespace": 6,  # 6 = File: namespace
        "gsrlimit": max_results,
    })


def _commons_files_near(latitude: float, longitude: float, radius_m: int = GEO_RADIUS_M,
                        max_results: int = 50) -> list[CommonsFile]:
    """Files geotagged within `radius_m` of the place. Raises on failure."""
    return _commons_files({
        "generator": "geosearch", "ggscoord": f"{latitude}|{longitude}",
        "ggsradius": radius_m, "ggsnamespace": 6, "ggslimit": max_results,
    })


def _commons_category_images(category: str, max_results: int = 20) -> list[str]:
    """Images in one Commons category, e.g. "Category:Phoenix Marketcity (Pune)",
    the category OSM links to the place (tag wikimedia_commons). Exactly this
    place, unlike a name search. Raises on failure."""
    return _commons_query({
        "generator": "categorymembers", "gcmtitle": category,
        "gcmtype": "file", "gcmlimit": max_results,
    })


def _carries_name(text: str, names: list[str]) -> bool:
    text = text.lower()
    for name in names:
        distinctive = [w for w in re.findall(r"[a-z0-9]+", name.lower())
                       if len(w) > 3 and w not in GENERIC_NAME_WORDS]
        if any(w in text for w in distinctive):
            return True
    return False


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _core_name(name: str) -> list[str]:
    """The words that make up the name on its own: the city dropped, and a
    leading/trailing category word ("Cafe", "Mall", "Clinic") dropped when
    what remains still identifies the place ("Ruby Hall Clinic" -> ruby hall;
    "College of Engineering" stays whole: "of engineering" is no name)."""
    words = [w for w in _words(name) if w not in CITY_WORDS]
    def identifies(ws):
        return bool(ws) and ws[0] not in NAME_LEAD_INS and any(len(w) > 3 and w not in GENERIC_NAME_WORDS for w in ws)
    while len(words) > 1 and words[0] in GENERIC_NAME_WORDS and identifies(words[1:]):
        words = words[1:]
    while len(words) > 1 and words[-1] in GENERIC_NAME_WORDS and identifies(words[:-1]):
        words = words[:-1]
    return words


def names_this_place(file_title: str, names: list[str]) -> bool:
    """The file name contains one of the place's names as a name of its own:
    "Seasons_Mall,_Pune_03" yes; "All_Seasons_Pizza", "AISSMS_College_of_
    Engineering,_Pune" (another college whose name ends like COEP's) no."""
    words = _words(file_title.removeprefix("File:"))
    for name in names:
        core = _core_name(name)
        if not core or not any(len(w) > 3 and w not in GENERIC_NAME_WORDS for w in core):
            continue
        n = len(core)
        for i in range(len(words) - n + 1):
            if words[i:i + n] == core and (i == 0 or words[i - 1] in NAME_LEAD_INS or words[i - 1].isdigit()):
                return True
    return False


def parse_bbox(raw) -> tuple[float, float, float, float] | None:
    """Nominatim's boundingbox ["minlat", "maxlat", "minlon", "maxlon"]."""
    try:
        south, north, west, east = (float(x) for x in raw)
    except (TypeError, ValueError):
        return None
    return (south, north, west, east) if south <= north and west <= east else None


def _inside(lat: float, lon: float, bbox, margin_m: float) -> bool:
    south, north, west, east = bbox
    dlat = margin_m / 111_195
    dlon = margin_m / (111_195 * max(math.cos(math.radians(lat)), 0.1))
    return south - dlat <= lat <= north + dlat and west - dlon <= lon <= east + dlon


def _is_point(bbox, latitude: float) -> bool:
    south, north, west, east = bbox
    return distance_m(south, west, north, east) < 2 * POINT_RADIUS_M


def search_radius_m(latitude: float, longitude: float, bbox) -> int:
    """Big enough to cover the place's outline plus the name band around it."""
    if bbox is None:
        return GEO_RADIUS_M
    south, north, west, east = bbox
    half_diagonal = distance_m(south, west, north, east) / 2
    return int(min(MAX_GEO_RADIUS_M, max(GEO_RADIUS_M, half_diagonal + GEO_RADIUS_M)))


def photos_near(files: list[CommonsFile], latitude: float, longitude: float, names: list[str],
                bbox=None) -> list[str]:
    """Geosearch results we trust, nearest first: taken inside the place's
    outline (+EDGE_MARGIN_M), or within POINT_RADIUS_M of a place mapped as a
    point (or with no outline known); within the search radius otherwise
    only if the file name names the place."""
    point = bbox is None or _is_point(bbox, latitude)
    radius = search_radius_m(latitude, longitude, bbox)
    kept = []
    for f in files:
        if f.lat is None or f.lon is None or not _is_usable_image(f.url):
            continue
        d = distance_m(latitude, longitude, f.lat, f.lon)
        at_place = d <= POINT_RADIUS_M if point else _inside(f.lat, f.lon, bbox, EDGE_MARGIN_M)
        if at_place or (d <= radius and names_this_place(f.title, names)):
            kept.append((d, f.url))
    return [u for _, u in sorted(kept)]


def photos_by_name(files: list[CommonsFile], latitude: float | None, longitude: float | None,
                   names: list[str]) -> list[str]:
    """Name-search results we trust: the file name carries the place's name AND
    the photo is provably in Pune: geotagged within NAME_SEARCH_MAX_KM of the
    place, or (no geotag) "Pune"/"Poona" in its name. Wrong photos are worse
    than none: they would make the image model see another building's stairs."""
    kept = []
    for f in files:
        if not _is_usable_image(f.url) or not names_this_place(f.title or f.url.rsplit("/", 1)[-1], names):
            continue
        if f.lat is not None and f.lon is not None and latitude is not None and longitude is not None:
            if distance_m(latitude, longitude, f.lat, f.lon) <= NAME_SEARCH_MAX_KM * 1000:
                kept.append(f.url)
        elif any(w in f.title.lower() or w in f.url.lower() for w in CITY_WORDS):
            kept.append(f.url)
    return kept


def _add_new(target: list[str], urls: list[str], cap: int = MAX_IMAGES) -> int:
    """Append the urls not yet in `target` (until it holds `cap`); how many were added."""
    added = 0
    for u in urls:
        if len(target) >= cap:
            break
        if u not in target:
            target.append(u)
            added += 1
    return added


# ── the agent ──────────────────────────────────────────────────────────────

def _read_pages(urls: list[str], names: list[str]):
    from app.agents.page_evidence import read_pages     # imports this module: import late
    return read_pages(urls, names)


def _website_evidence(tags: dict, names: list[str]):
    from app.agents.website_evidence import collect_website_evidence
    return collect_website_evidence(tags, names)


# ── photos from a web image search ───────────────────────────────────────
# Commons rarely has entrance or interior photos of a Pune place, and the
# image agent can only judge what it sees. A web image search ("<name> Pune
# entrance") finds the photos people post: hospital and mall galleries,
# news reports, blogs. Wrong photos are worse than none, so a result is kept
# only when the page title names the place (as a name of its own) and the
# title or address says Pune and no other city (Phoenix Marketcity is also in
# Mumbai, Bengaluru and Chennai). Sites whose terms forbid automated access
# are skipped, and each image host's robots.txt is respected.
MAX_TOTAL_IMAGES = 12           # what the image agent analyses per place
MAX_SEARCH_PHOTOS = 6
SEARCH_PHOTO_MIN_PX = 400       # smaller pictures are thumbnails and icons
SEARCH_PHOTO_QUERY = "{name} Pune entrance"
OTHER_CITIES = {
    "mumbai", "bombay", "thane", "bengaluru", "bangalore", "chennai", "madras", "delhi", "noida", "gurgaon",
    "gurugram", "hyderabad", "kolkata", "ahmedabad", "surat", "nagpur", "nashik", "aurangabad", "indore",
    "lucknow", "jaipur", "kochi", "goa", "chandigarh", "bhopal", "vashi", "kurla", "whitefield", "dubai",
}
NOT_THE_PLACE_WORDS = {"near", "nearby", "opposite", "hotels", "flats", "apartments", "rent", "sale"}


def _image_search(query: str) -> list[dict]:
    from app.search import search_images
    return search_images(query, max_results=20).results


@lru_cache(maxsize=256)
def _robots_for(root: str):
    from app.agents.website_evidence import _robots
    return _robots(root)


def _image_allowed(url: str) -> bool:
    from app.agents.website_evidence import ROBOTS_AGENT
    parts = urlsplit(url)
    rules = _robots_for(f"{parts.scheme}://{parts.netloc}/")
    return rules is None or rules.can_fetch(ROBOTS_AGENT, url)


def _pixels(value) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def search_photos(names: list[str], search=None, allowed=None) -> tuple[list[str], dict[str, int]]:
    """Up to MAX_SEARCH_PHOTOS image urls from a web image search that
    provably show this place, and why the others were dropped."""
    from app.agents.page_evidence import is_snippet_only
    search, allowed = search or _image_search, allowed or _image_allowed
    kept: list[str] = []
    dropped: dict[str, int] = {}

    def drop(reason: str):
        dropped[reason] = dropped.get(reason, 0) + 1

    for r in search(SEARCH_PHOTO_QUERY.format(name=names[0])):
        image, page, title = r.get("image") or "", r.get("url") or "", r.get("title") or ""
        if urlsplit(image).netloc.endswith("wikimedia.org"):
            image = image.split("?", 1)[0]          # same file as the Commons tier finds (no ?utm_source=)
        if not image.startswith(("http://", "https://")) or image in kept:
            continue
        path_words = set(_words(urlsplit(image).path.rsplit("/", 1)[-1]))
        title_words = set(_words(title))
        where = title_words | set(_words(page)) | set(_words(urlsplit(image).path))
        width, height = _pixels(r.get("width")), _pixels(r.get("height"))
        if is_snippet_only(image) or is_snippet_only(page):
            drop("site does not allow automated access")
        elif urlsplit(image).path.lower().endswith((".svg", ".gif")) or (path_words | title_words) & IMAGE_NAME_BLOCKLIST:
            drop("logo, map or poster")
        elif (width and width < SEARCH_PHOTO_MIN_PX) or (height and height < SEARCH_PHOTO_MIN_PX):
            drop("too small")
        elif not names_this_place(title, names) or title_words & NOT_THE_PLACE_WORDS:
            drop("title does not name the place")
        elif not where & set(CITY_WORDS) or where & OTHER_CITIES:
            drop("not shown to be in Pune")
        elif not allowed(image):
            drop("robots.txt")
        else:
            kept.append(image)
            if len(kept) >= MAX_SEARCH_PHOTOS:
                break
    return kept, dropped


def _supplementary(status: str) -> str:
    """Result pages and official websites ADD text; one that cannot be read
    (a broken TLS setup, a site that times out) is noted, but it must not
    mark the whole evidence as failed: that would re-collect it forever."""
    return "not read: " + status.split(":", 1)[1].strip() if status.startswith("unavailable") else status


MAX_WEBSITE_PHOTOS = 6


def full_text_sentences(source_urls: list[str], tags: dict, names: list[str],
                        status: dict[str, str], photos_out: list[str] | None = None) -> list[EvidenceSentence]:
    """Sentences of the relevant result pages and of the official website.
    The website's own photos (entrances, interiors, facilities: what Commons
    rarely has) are appended to photos_out when given."""
    sentences: list[EvidenceSentence] = []
    try:
        pages = _read_pages(source_urls, names)
        sentences += [EvidenceSentence(text=e.text, source="result page", url=e.url, context=e.heading)
                      for e in pages.excerpts]
        status["result_pages"] = _supplementary(pages.status)
    except Exception as e:
        status["result_pages"] = f"not read: {type(e).__name__}: {e}"
    try:
        site = _website_evidence(tags, names)
        sentences += [EvidenceSentence(text=x.text, source="official website", url=x.url)
                      for x in site.sentences]
        if photos_out is not None:
            photos_out.extend(p.url for p in site.photos[:MAX_WEBSITE_PHOTOS])
        status["website"] = _supplementary(site.status)
    except Exception as e:
        status["website"] = f"not read: {type(e).__name__}: {e}"
    return sentences


def fetch_web_evidence(input: WebEvidenceInput, full_text: bool = True, progress=None) -> WebEvidenceOutput:
    """full_text=False skips reading result pages and the official website
    (scripts that read them themselves). progress(message) reports each
    phase (the app's live timeline)."""
    say = progress or (lambda message: None)
    say("1/5 OpenStreetMap: looking up the place's map tags")
    status: dict[str, str] = {}
    tags: dict = {}
    alt_names: list[str] = []
    bbox = None

    # 1. OSM tags
    try:
        if input.osm_ref:
            obj = _lookup_object(input.osm_ref)
            if obj is None:
                status["osm"] = f"unavailable: Nominatim has no object {input.osm_ref}"
            else:
                tags = obj.get("extratags") or {}
                alt_names = _alternative_names(obj.get("namedetails") or {}, input.location_name)
                bbox = parse_bbox(obj.get("boundingbox"))
                status["osm"] = f"ok (looked up {input.osm_ref})"
        else:
            tags = _reverse_geocode_tags(input.latitude, input.longitude)
            status["osm"] = "ok (by coordinates: no OSM id stored)"
    except Exception as e:
        status["osm"] = f"unavailable: {type(e).__name__}: {e}"

    names = [_clean_name(input.location_name) or input.location_name] + alt_names

    # 2. Web text
    say(f"2/5 Google (Serper): searching accessibility mentions of “{names[0]}”")
    text_snippets, source_urls, status["web_text"] = search_text_results(names)
    if full_text:
        say(f"3/5 reading the result pages ({len(source_urls)} found) and the official website")
    website_photos: list[str] = []
    sentences = full_text_sentences(source_urls, tags, names, status, website_photos) if full_text else []

    # 3. Images, ranked by how sure we are they show THIS place:
    #    a. the place's own Commons category (OSM links it);
    #    b. photos named after the place: geotagged at/near it, or found by
    #       name and provably in Pune;
    #    c. unnamed photos taken at the place (inside its outline, or at its
    #       doorstep): can show a neighbour, so they come last.
    # The third run showed why all tiers are collected and then ranked: the
    # first match (two unnamed photos at Seasons Mall's map point) used to
    # hide five photos called "Seasons_Mall,_Pune_0n".
    say("4/5 photos: Wikimedia Commons (taken at or named after the place)")
    image_urls: list[str] = []
    has_coords = bool(input.latitude or input.longitude)
    try:
        counts: dict[str, int] = {}
        category = tags.get("wikimedia_commons", "")
        if category.startswith("Category:"):
            counts["from its Commons category"] = _add_new(
                image_urls, [u for u in _commons_category_images(category) if _is_usable_image(u)])
        named_near: list[str] = []
        unnamed_near: list[str] = []
        if len(image_urls) < MAX_IMAGES and has_coords:
            radius = search_radius_m(input.latitude, input.longitude, bbox)
            near_files = _commons_files_near(input.latitude, input.longitude, radius)
            titles = {f.url: f.title for f in near_files}
            for url in photos_near(near_files, input.latitude, input.longitude, names, bbox):
                (named_near if names_this_place(titles.get(url, ""), names) else unnamed_near).append(url)
        if len(image_urls) < MAX_IMAGES:
            counts["named, taken at or near it"] = _add_new(image_urls, named_near)
        if len(image_urls) < MAX_IMAGES:
            for name in names:
                by_name = photos_by_name(_search_commons_files(name),
                                         input.latitude if has_coords else None,
                                         input.longitude if has_coords else None, names)
                if by_name:
                    counts["named, found by name, in Pune"] = _add_new(image_urls, by_name)
                    break
        if len(image_urls) < MAX_IMAGES:
            counts["unnamed, taken at the place"] = _add_new(image_urls, unnamed_near)
        image_urls = image_urls[:MAX_IMAGES]
        if image_urls:
            how = ", ".join(f"{n} {label}" for label, n in counts.items() if n)
            status["images"] = f"ok ({len(image_urls)} kept: {how})"
        else:
            status["images"] = "ok: no usable photos found on Wikimedia Commons"
    except Exception as e:
        status["images"] = f"unavailable: {type(e).__name__}: {e}"

    # The official website's photos come after the provable Commons ones
    # (the image agent's scene filter drops banners, logos and people), then
    # photos from a web image search that name the place.
    added = _add_new(image_urls, website_photos, MAX_TOTAL_IMAGES)
    if added:
        status["images"] = status.get("images", "ok") + f"; {added} from the official website"
    if full_text and len(image_urls) < MAX_TOTAL_IMAGES:
        say("5/5 photos: web image search for the entrance")
        try:
            found, dropped = search_photos(names)
            added = _add_new(image_urls, found, MAX_TOTAL_IMAGES)
            why = ", ".join(f"{n} {reason}" for reason, n in sorted(dropped.items(), key=lambda x: -x[1])[:3])
            status["image_search"] = (f"ok: {added} photos naming the place" if added else
                                      "ok: no photo naming the place") + (f" (dropped: {why})" if why else "")
        except Exception as e:
            status["image_search"] = f"not searched: {type(e).__name__}: {str(e)[:80]}"

    return WebEvidenceOutput(
        location_id=input.location_id,
        osm_tags=_osm_tags(tags),
        image_urls=image_urls,
        text_snippets=text_snippets,
        source_urls=source_urls,
        sentences=sentences,
        source_status=status,
    )


if __name__ == "__main__":
    # Logic-only test (no network) — tag extraction correctness
    fake_tags = {"wheelchair": "yes", "ramp": "yes", "opening_hours": "Mo-Su 09:00-21:00", "name": "Test Place"}
    extracted = _osm_tags(fake_tags)
    assert len(extracted) == 2
    assert any(t.key == "wheelchair" and t.value == "yes" for t in extracted)
    assert any(t.key == "ramp" and t.value == "yes" for t in extracted)
    print("Tag extraction logic verified correct (no network involved)")

    # Full live test — hits Nominatim, ddgs, and Wikimedia Commons
    result = fetch_web_evidence(WebEvidenceInput(
        location_id="loc_test",
        location_name="Phoenix Avenue of Stars",
        latitude=18.56204,
        longitude=73.91666,
        osm_ref="W169256025",
    ))
    print(result.model_dump_json(indent=2))
