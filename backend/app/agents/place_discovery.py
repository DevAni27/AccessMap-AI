"""
Place Discovery Agent (Step 5): finds real places of the same kind near a
place, straight from OpenStreetMap, so recommendations are never limited to
the places someone happened to store or seed.

    nearby_places(category, lat, lon, radius_m) -> [DiscoveredPlace]

How:
  * The OSM tags that define a category are the SAME table the Location
    Resolution agent uses (CATEGORY_MAP: amenity=hospital -> hospital, ...),
    so nothing here is a hand-made list of places.
  * One Overpass API query: every named node / way / relation with one of
    those tags within the radius ("around"), with its centre and tags.
    Public Overpass servers are often busy (HTTP 429/504), so three servers
    are tried, and if none answers, Nominatim (the geocoder the Location
    Resolution agent already uses) is searched for each tag's word ("hospital",
    "clinic", ...) inside a box around the place, keeping only results whose
    OSM tag really is one of the category's tags.
  * Ranked for assessment: places whose OSM tags already say something about
    wheelchair access first (they will have evidence), then places with a
    website or Wikidata entry (more text to read), then the nearest.

No database access in this file (see contracts.py).
"""

import math
from dataclasses import dataclass, field

import requests

from app.agents.location_resolution import CATEGORY_MAP
from app.http_utils import USER_AGENT, Throttle

OVERPASS_URLS = ["https://overpass-api.de/api/interpreter",
                 "https://overpass.private.coffee/api/interpreter",
                 "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
TIMEOUT = 40
MAX_RESULTS = 80
_PREFIX = {"node": "N", "way": "W", "relation": "R"}

overpass_throttle = Throttle(1.0)


class DiscoveryError(RuntimeError):
    pass


@dataclass
class DiscoveredPlace:
    osm_ref: str
    name: str
    category: str
    latitude: float
    longitude: float
    distance_m: float
    tags: dict = field(default_factory=dict)
    source: str = "overpass"                 # "overpass" | "nominatim"

    @property
    def kind(self) -> tuple[str, str] | None:
        """The OSM tag that made it this category, e.g. ("historic", "castle")."""
        for k, v in tag_filters(self.category):
            if self.tags.get(k) == v:
                return (k, v)
        return None

    @property
    def address(self) -> str | None:
        parts = [self.tags.get(k) for k in ("addr:housenumber", "addr:street", "addr:suburb", "addr:city")]
        parts = [p for p in parts if p]
        return ", ".join(parts) if parts else None

    def priority(self) -> tuple:
        """Smaller = assess first."""
        has_access_tag = any(k == "wheelchair" or k.startswith("wheelchair:") or k == "toilets:wheelchair"
                             for k in self.tags)
        has_text = bool(self.tags.get("website") or self.tags.get("contact:website") or self.tags.get("wikidata"))
        return (not has_access_tag, not has_text, self.distance_m)


def tag_filters(category: str) -> list[tuple[str, str]]:
    """The OSM key=value pairs that make a place belong to `category`."""
    return sorted((k, v) for (k, v), c in CATEGORY_MAP.items() if c == category)


def build_query(category: str, latitude: float, longitude: float, radius_m: int) -> str:
    """One statement per OSM key, values as an exact-match regex: light on the server."""
    filters = tag_filters(category)
    if not filters:
        raise DiscoveryError(f"no OpenStreetMap tags are known for category {category!r}")
    around = f"(around:{int(radius_m)},{latitude:.6f},{longitude:.6f})"
    by_key: dict[str, list[str]] = {}
    for k, v in filters:
        by_key.setdefault(k, []).append(v)
    body = "\n".join(f'  nwr["{k}"~"^({"|".join(vs)})$"]["name"]{around};' for k, vs in sorted(by_key.items()))
    return f"[out:json][timeout:25];\n(\n{body}\n);\nout center tags {MAX_RESULTS * 2};"


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def parse_elements(data: dict, category: str, latitude: float, longitude: float) -> list[DiscoveredPlace]:
    places: dict[str, DiscoveredPlace] = {}
    for el in (data or {}).get("elements", []):
        prefix = _PREFIX.get(el.get("type"))
        tags = el.get("tags") or {}
        name = (tags.get("name:en") or tags.get("name") or "").strip()
        lat = el.get("lat", (el.get("center") or {}).get("lat"))
        lon = el.get("lon", (el.get("center") or {}).get("lon"))
        if not prefix or not name or lat is None or lon is None:
            continue
        ref = f"{prefix}{el.get('id')}"
        places[ref] = DiscoveredPlace(osm_ref=ref, name=name, category=category, latitude=float(lat),
                                      longitude=float(lon), tags=tags,
                                      distance_m=round(distance_m(latitude, longitude, float(lat), float(lon))))
    # the same place drawn twice (a building and a point): keep one per name
    by_name: dict[str, DiscoveredPlace] = {}
    for p in sorted(places.values(), key=lambda p: p.priority()):
        by_name.setdefault(p.name.casefold(), p)
    return sorted(by_name.values(), key=lambda p: p.priority())[:MAX_RESULTS]


class ServerAnswer(RuntimeError):
    """A server answered, but not with usable JSON (busy page, rate limit)."""


def _post(url: str, query: str) -> dict:
    overpass_throttle.wait()
    r = requests.post(url, data={"data": query}, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
    if r.status_code != 200:
        raise ServerAnswer(f"HTTP {r.status_code}")
    try:
        return r.json()
    except ValueError:
        raise ServerAnswer(f"not JSON ({' '.join(r.text.split())[:60]!r})")


# ── Nominatim fallback ────────────────────────────────────────────────────
def viewbox(latitude: float, longitude: float, radius_m: int) -> str:
    dlat = radius_m / 111_320
    dlon = radius_m / (111_320 * max(0.2, math.cos(math.radians(latitude))))
    return f"{longitude - dlon:.6f},{latitude + dlat:.6f},{longitude + dlon:.6f},{latitude - dlat:.6f}"


def _nominatim(params: dict) -> list[dict]:
    from app.http_utils import nominatim_throttle
    nominatim_throttle.wait()
    r = requests.get(NOMINATIM_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=20)
    if r.status_code != 200:
        raise ServerAnswer(f"HTTP {r.status_code}")
    return r.json()


def nominatim_places(category: str, latitude: float, longitude: float, radius_m: int,
                     search=_nominatim) -> list[DiscoveredPlace]:
    filters = set(tag_filters(category))
    words = sorted({v.replace("_", " ") for _, v in filters})
    elements = []
    for word in words:
        for r in search({"q": word, "format": "jsonv2", "viewbox": viewbox(latitude, longitude, radius_m),
                         "bounded": 1, "limit": 40, "extratags": 1, "namedetails": 1, "countrycodes": "in"}):
            if (r.get("category"), r.get("type")) not in filters:
                continue                                     # "Hospital Road" is not a hospital
            names = r.get("namedetails") or {}
            tags = {**(r.get("extratags") or {}), r["category"]: r["type"],
                    "name": names.get("name:en") or names.get("name") or r.get("name", "")}
            elements.append({"type": r.get("osm_type"), "id": r.get("osm_id"), "lat": float(r["lat"]),
                             "lon": float(r["lon"]), "tags": tags})
    places = parse_elements({"elements": elements}, category, latitude, longitude)
    places = [p for p in places if p.distance_m <= radius_m * 1.05]       # the box's corners are further out
    for p in places:
        p.source = "nominatim"
    return places


def nearby_places(category: str, latitude: float, longitude: float, radius_m: int, post=None,
                  search=None) -> list[DiscoveredPlace]:
    post = post or _post                     # looked up at call time, so tests can replace the network
    search = search or _nominatim
    query = build_query(category, latitude, longitude, radius_m)
    errors = []
    for url in OVERPASS_URLS:
        try:
            return parse_elements(post(url, query), category, latitude, longitude)
        except (requests.RequestException, ServerAnswer, ValueError) as e:
            errors.append(f"{url.split('/')[2]}: {e if isinstance(e, ServerAnswer) else type(e).__name__}")
    try:
        return nominatim_places(category, latitude, longitude, radius_m, search)
    except (requests.RequestException, ServerAnswer, ValueError, KeyError) as e:
        errors.append(f"nominatim: {e if isinstance(e, ServerAnswer) else type(e).__name__}")
    raise DiscoveryError("OpenStreetMap did not answer (Overpass servers and Nominatim): " + "; ".join(errors))


# ── what kind of place the target is, and its grounds ─────────────────────
@dataclass
class TargetInfo:
    kind: tuple[str, str] | None                       # e.g. ("historic", "castle")
    bbox: tuple[float, float, float, float] | None     # south, north, west, east (its grounds)


def describe_target(osm_ref: str | None, lookup=None) -> TargetInfo:
    """The target's own OSM tag and outline (one Nominatim lookup); empty if unknown."""
    if not osm_ref:
        return TargetInfo(None, None)
    from app.agents.web_evidence import lookup_object, parse_bbox
    try:
        obj = (lookup or lookup_object)(osm_ref) or {}
    except Exception:
        return TargetInfo(None, None)
    kind = (obj.get("category"), obj.get("type")) if obj.get("category") and obj.get("type") else None
    return TargetInfo(kind, parse_bbox(obj.get("boundingbox")))


def inside(place: DiscoveredPlace, bbox) -> bool:
    if not bbox:
        return False
    south, north, west, east = bbox
    return south <= place.latitude <= north and west <= place.longitude <= east


def rank_for_target(places: list[DiscoveredPlace], target: TargetInfo) -> list[DiscoveredPlace]:
    """Drop places inside the target's own grounds (a university's departments
    are the university, not an alternative to it), and put places of the
    SAME kind first (for a palace, other monuments and museums before parks
    and escape rooms), keeping the usual priority within each group."""
    kept = [p for p in places if not inside(p, target.bbox)]
    if target.kind is None:
        return kept
    return sorted(kept, key=lambda p: (p.kind != target.kind and (p.kind or ("", ""))[0] != target.kind[0],
                                       p.priority()))
