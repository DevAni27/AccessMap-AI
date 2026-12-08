"""
Location Resolution Agent.

Given a place name (e.g. "Phoenix Marketcity Pune"), resolves it to a
specific geographic location: coordinates, address, and a best-guess
category.

Uses Nominatim (OpenStreetMap's free geocoding API) — no API key needed,
but their usage policy requires max 1 request/second and a real
User-Agent identifying the app (their default-library-UA is explicitly
disallowed — that's why we set one in app/http_utils.py rather than using
requests' default).
"""

import re
import uuid

import requests

from app.agents.contracts import LocationResolutionInput, LocationResolutionOutput
from app.http_utils import USER_AGENT, nominatim_throttle

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"

# Nominatim reports an object's kind as "node"/"way"/"relation". osm_ref is
# that kind's one-letter prefix + the OSM id (way 123 -> "W123"); it is the
# key we use to avoid storing the same real-world place twice.
_OSM_TYPE_PREFIX = {"node": "N", "way": "W", "relation": "R"}

# Project scope is Pune only. Constraining Nominatim's search to Pune's
# bounding box eliminates the most common ambiguity: a generic name (e.g.
# "City Hospital") matching a place in a completely different city or
# country. viewbox + bounded=1 tells Nominatim to only consider results
# inside this box, not just prefer them.
# Format is left,top,right,bottom = min_lon,max_lat,max_lon,min_lat
PUNE_VIEWBOX = "73.70,18.70,74.00,18.40"

# Nominatim returns (class, type) tags. We map the ones we expect to see
# for our 5 categories — anything unmapped falls back to "unknown" rather
# than guessing wrong. When we seed the curated Pune dataset we already
# know each location's category and pass it in directly.
VALID_CATEGORIES = {"hospital", "mall", "restaurant", "college", "tourist_attraction"}

CATEGORY_MAP = {
    ("amenity", "hospital"): "hospital",
    ("amenity", "clinic"): "hospital",
    ("amenity", "doctors"): "hospital",
    ("healthcare", "hospital"): "hospital",
    ("healthcare", "clinic"): "hospital",

    ("shop", "mall"): "mall",
    ("shop", "department_store"): "mall",

    ("amenity", "restaurant"): "restaurant",
    ("amenity", "cafe"): "restaurant",
    ("amenity", "fast_food"): "restaurant",
    ("amenity", "food_court"): "restaurant",
    ("amenity", "bar"): "restaurant",
    ("amenity", "pub"): "restaurant",

    ("amenity", "university"): "college",
    ("amenity", "college"): "college",

    ("tourism", "attraction"): "tourist_attraction",
    ("tourism", "museum"): "tourist_attraction",
    ("tourism", "viewpoint"): "tourist_attraction",
    ("tourism", "gallery"): "tourist_attraction",
    ("tourism", "zoo"): "tourist_attraction",
    ("tourism", "theme_park"): "tourist_attraction",
    ("historic", "fort"): "tourist_attraction",
    ("historic", "monument"): "tourist_attraction",
    ("historic", "castle"): "tourist_attraction",
    ("historic", "ruins"): "tourist_attraction",
    ("leisure", "park"): "tourist_attraction",
}

# Kinds of OSM object that are never the place a user means, but often
# share its name: the metro station called "Ruby Hall Clinic" is not the
# hospital. Used only when no candidate maps to one of our categories.
NON_PLACE_CLASSES = {
    "railway", "public_transport", "highway", "route", "waterway", "boundary",
    "landuse", "natural", "aeroway", "place",
}


def choose_candidate(results: list[dict]) -> dict:
    """Pick which Nominatim candidate is the place the user meant.

    Nominatim ranks by name match and prominence, so an object of the wrong
    KIND can come first (a metro station named after the hospital next to
    it). We prefer, in order: the first candidate whose type maps to one of
    our categories; else the first candidate that is not transport or
    infrastructure; else simply the first."""
    for result in results:
        if (result.get("category"), result.get("type")) in CATEGORY_MAP:
            return result
    for result in results:
        if result.get("category") not in NON_PLACE_CLASSES:
            return result
    return results[0]


# Words in a place's NAME that say what it is, for objects whose OSM tag is
# not in CATEGORY_MAP (e.g. building=yes). Checked in this order; no LLM.
NAME_RULES: list[tuple[str, re.Pattern]] = [
    ("hospital", re.compile(r"\b(hospital|clinic|medical|nursing home|health ?care|diagnostic|maternity)\b", re.I)),
    ("college", re.compile(r"\b(college|university|institute|vidyapeeth|vidyapith|academy|school of)\b", re.I)),
    ("mall", re.compile(r"\b(mall|marketcity|shopping (centre|center)|plaza|arcade)\b", re.I)),
    ("restaurant", re.compile(r"\b(restaurant|cafe|café|bakery|dhaba|eatery|bistro|kitchen|biryani|"
                              r"misal|canteen|food)\b", re.I)),
    ("tourist_attraction", re.compile(r"\b(wada|museum|palace|fort|temple|mandir|garden|park|memorial|lake|"
                                      r"gallery|caves?|zoo|sanctuary|monument)\b", re.I)),
]


def classify_category_by_name(name: str) -> str:
    """Fallback for when OSM's own tag does not map to a category: the
    words of the name ("Sahyadri Hospital", "Vohuman Cafe"). "unknown" if
    none matches (the place is still assessed; only grouping is affected)."""
    for category, rx in NAME_RULES:
        if rx.search(name or ""):
            return category
    return "unknown"


def _build_osm_ref(result: dict) -> str | None:
    """Stable OpenStreetMap identity for a Nominatim result, e.g. "W123456".
    Returns None if Nominatim gave no usable id."""
    prefix = _OSM_TYPE_PREFIX.get(result.get("osm_type"))
    osm_id = result.get("osm_id")
    if prefix is None or osm_id is None:
        return None
    return f"{prefix}{osm_id}"


def search_candidates(query: str) -> list[dict]:
    """Nominatim's candidates (at most 5, best first) for a place name,
    restricted to Pune. Raises requests exceptions on network failure."""
    nominatim_throttle.wait()
    response = requests.get(
        NOMINATIM_URL,
        params={
            "q": query,
            "format": "jsonv2",
            "limit": 5,
            "addressdetails": 1,
            "viewbox": PUNE_VIEWBOX,
            "bounded": 1,
        },
        headers={"User-Agent": USER_AGENT},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def resolve_location(input: LocationResolutionInput) -> LocationResolutionOutput:
    results = search_candidates(input.query)

    if not results:
        raise ValueError(f"Nominatim found no match for: {input.query!r} within Pune")

    result = choose_candidate(results)
    if len(results) > 1:
        print(f"[disambiguation] {len(results)} matches within Pune for {input.query!r} "
              f"— using: {result.get('display_name')}")

    osm_class = result.get("category", "")
    osm_type = result.get("type", "")
    category = CATEGORY_MAP.get((osm_class, osm_type), "unknown")
    name = result.get("display_name", "").split(",")[0].strip() or input.query
    if category == "unknown":
        category = classify_category_by_name(name)

    # Our own stable id — used everywhere else in the pipeline instead of
    # OSM's id, so we're not coupled to a third party's identifiers.
    location_id = f"loc_{uuid.uuid4().hex[:12]}"

    return LocationResolutionOutput(
        location_id=location_id,
        name=name,
        category=category,
        latitude=float(result["lat"]),
        longitude=float(result["lon"]),
        address=result.get("display_name"),
        osm_ref=_build_osm_ref(result),
    )


if __name__ == "__main__":
    # Run this directly to test: python -m app.agents.location_resolution
    # (from backend/, venv active)
    test_input = LocationResolutionInput(query="Phoenix Marketcity Pune")
    result = resolve_location(test_input)
    print(result.model_dump_json(indent=2))
