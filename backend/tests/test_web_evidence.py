"""Offline tests for the Web Evidence agent: relevance filtering, the
multi-attempt search, per-source status, and lookup by OSM id.

Every network call (Nominatim, ddgs, Wikimedia) is replaced by a fake; the
fake DuckDuckGo answers are modelled on what it really returned for
Phoenix Avenue of Stars and Ruby Hall Clinic."""

import pytest

from app.agents import web_evidence as we
from app.agents.contracts import WebEvidenceInput


class NoResults(Exception):
    """Stands in for ddgs's DDGSException: No results found."""


@pytest.fixture(autouse=True)
def no_throttle(monkeypatch):
    monkeypatch.setattr(we.ddgs_throttle, "wait", lambda: None)
    monkeypatch.setattr(we.nominatim_throttle, "wait", lambda: None)
    # reading result pages / official websites is tested on its own below
    from app.agents.page_evidence import PageEvidence
    from app.agents.website_evidence import WebsiteEvidence
    monkeypatch.setattr(we, "_read_pages", lambda urls, names: PageEvidence(status="ok: no relevant result pages to read"))
    monkeypatch.setattr(we, "_website_evidence",
                        lambda tags, names: WebsiteEvidence(website=None, found_via="none", status="ok: none"))


def result(title="", body="", href=""):
    return {"title": title, "body": body, "href": href}


GOOD = result("Ruby Hall Clinic Pune - Facilities", "Wheelchair ramps and lifts are available at the Pune campus.",
              "https://example.org/pune/ruby-hall")


# ── names ────────────────────────────────────────────────────────────────

def test_clean_name_drops_the_city_word():
    assert we._clean_name("Ruby Hall Clinic Pune") == "Ruby Hall Clinic"
    assert we._clean_name("Pune Central Mall") == "Central Mall"
    assert we._clean_name("Punekar Sweets") == "Punekar Sweets"        # only the whole word


def test_alternative_names_come_from_osm_and_skip_the_primary():
    details = {"name": "Phoenix Avenue of Stars", "alt_name": "Phoenix Marketcity",
               "alt_name:mr": "marathi", "old_name": "Phoenix Marketcity; Phoenix Mall", "short_name": "PAS"}
    assert we._alternative_names(details, "Phoenix Avenue of Stars") == ["Phoenix Marketcity", "Phoenix Mall"]
    assert we._alternative_names({"alt_name": "ruby hall clinic pune"}, "Ruby Hall Clinic") == []
    assert we._alternative_names({}, "Anything") == []


# ── relevance ────────────────────────────────────────────────────────────

def test_relevant_snippet_is_kept():
    assert we._is_relevant(GOOD, ["Ruby Hall Clinic"])


def test_name_in_the_title_only_counts():
    """The real Ruby Hall result 'Accessibility Options: Lifts ... Disabled People' had the name
    only in its title / URL, never in the snippet body."""
    r = result("Ruby Hall Clinic, Pune - Hospital facilities",
               "Accessibility Options Lifts / Escalators Accessible to Disabled People", "https://x.org/pune/1")
    assert we._is_relevant(r, ["Ruby Hall Clinic"])


def test_chain_in_another_city_is_rejected():
    kurla = result("Phoenix Marketcity Kurla", "Visitors needing a wheelchair can ask at the help desk.",
                   "https://www.phoenixmarketcity.com/mumbai")
    assert not we._is_relevant(kurla, ["Phoenix Marketcity"])
    pune = result("Phoenix Marketcity Pune", "Visitors needing a wheelchair can ask at the help desk.",
                  "https://www.phoenixmarketcity.com/pune")
    assert we._is_relevant(pune, ["Phoenix Marketcity"])


def test_unrelated_accessibility_text_is_rejected():
    r = result("", "Wheelchair accessible seating is offered at all price points on a first come basis in Pune.")
    assert not we._is_relevant(r, ["Phoenix Avenue of Stars"])


def test_vague_accessibility_without_a_specific_keyword_is_rejected():
    r = result("Phoenix Avenue of Stars Pune", "Easy accessibility and a convenient shopping experience in Pune.")
    assert not we._is_relevant(r, ["Phoenix Avenue of Stars"])


def test_keywords_need_word_boundaries():
    r = result("Phoenix Avenue of Stars Pune", "Pune startup RampMyCity launches a rampage of offers at Phoenix Avenue of Stars.")
    assert not we._is_relevant(r, ["Phoenix Avenue of Stars"])
    tramp = result("Phoenix Avenue of Stars Pune", "A tramp walked past Phoenix Avenue of Stars in Pune.")
    assert not we._is_relevant(tramp, ["Phoenix Avenue of Stars"])


def test_a_generic_name_needs_the_full_phrase():
    assert we._is_about_place("city hospital pune", ["City Hospital"])
    assert not we._is_about_place("the hospital in pune", ["City Hospital"])


def test_one_distinctive_word_is_not_enough_for_a_two_word_name():
    assert not we._is_about_place("ruby tuesday restaurant pune", ["Ruby Hall Clinic"])


def test_snippet_text_carries_the_title_unless_already_in_the_body():
    assert we._snippet_text(result("Title", "Body text")) == "Title — Body text"
    assert we._snippet_text(result("Title", "About Title here")) == "About Title here"
    assert we._snippet_text(result("", "Body text")) == "Body text"


# ── multi-attempt search ─────────────────────────────────────────────────

def fake_ddgs(monkeypatch, behaviour):
    calls = []

    def fake(query, max_results):
        calls.append(query)
        return behaviour(len(calls), query)

    monkeypatch.setattr(we, "_ddgs_text", fake)
    return calls


def test_search_retries_after_random_failures(monkeypatch):
    def behaviour(n, query):
        if n < 3:
            raise NoResults("No results found.")
        return [GOOD]

    calls = fake_ddgs(monkeypatch, behaviour)
    snippets, status = we.search_text_snippets(["Ruby Hall Clinic"])
    assert status == "ok" and len(snippets) == 1 and len(calls) == len(we.QUERY_TEMPLATES)
    assert all("Pune" in q and '"' not in q and " OR " not in q for q in calls)   # plain wordings


def test_search_uses_alternative_names_too(monkeypatch):
    calls = fake_ddgs(monkeypatch, lambda n, q: (_ for _ in ()).throw(NoResults("none")))
    we.search_text_snippets(["Phoenix Avenue of Stars", "Phoenix Marketcity"])
    assert any("Phoenix Marketcity" in q for q in calls) and any("Avenue of Stars" in q for q in calls)
    assert len(calls) == we.MAX_SEARCH_ATTEMPTS


def test_all_attempts_failing_is_unavailable_not_empty(monkeypatch):
    fake_ddgs(monkeypatch, lambda n, q: (_ for _ in ()).throw(NoResults("No results found.")))
    snippets, status = we.search_text_snippets(["Ruby Hall Clinic"])
    assert snippets == [] and status.startswith("unavailable") and "only 0 of 5 search attempt(s)" in status


def test_results_without_accessibility_text_is_a_finding_not_a_failure(monkeypatch):
    marketing = result("Ruby Hall Clinic Pune", "A premier multi-specialty hospital in Pune.", "https://x/pune")
    fake_ddgs(monkeypatch, lambda n, q: [marketing] * 5)
    snippets, status = we.search_text_snippets(["Ruby Hall Clinic"])
    assert snippets == [] and status.startswith("ok: nothing relevant") and not status.startswith("unavailable")


def test_search_stops_once_enough_snippets_are_found(monkeypatch):
    def behaviour(n, q):
        return [result("Ruby Hall Clinic Pune", f"Wheelchair ramp number {n}{i} at the entrance.", "https://x/pune")
                for i in range(3)]

    calls = fake_ddgs(monkeypatch, behaviour)
    snippets, _ = we.search_text_snippets(["Ruby Hall Clinic"])
    assert len(snippets) == we.MAX_SNIPPETS and len(calls) == 1


def test_duplicate_snippets_are_stored_once(monkeypatch):
    fake_ddgs(monkeypatch, lambda n, q: [GOOD, GOOD])
    snippets, _ = we.search_text_snippets(["Ruby Hall Clinic"])
    assert len(snippets) == 1


def test_a_failed_attempt_between_good_ones_does_not_lose_results(monkeypatch):
    def behaviour(n, q):
        if n == 2:
            raise TimeoutError("mojeek timed out")
        return [result("Ruby Hall Clinic Pune", f"Wheelchair ramp {n} at the main entrance.", "https://x/pune")]

    fake_ddgs(monkeypatch, behaviour)
    snippets, status = we.search_text_snippets(["Ruby Hall Clinic"])
    assert status == "ok" and len(snippets) == we.MAX_SNIPPETS      # attempt 2 failed, 1/3/4 delivered


def test_one_working_search_is_too_little_to_say_nothing_is_there(monkeypatch):
    """The real Ruby Hall run: 1 search returned results, 2 failed."""
    marketing = result("Ruby Hall Clinic Pune", "A premier multi-specialty hospital in Pune.", "https://x/pune")

    def behaviour(n, q):
        if n == 1:
            return [marketing] * 5
        raise NoResults("No results found.")

    fake_ddgs(monkeypatch, behaviour)
    snippets, status = we.search_text_snippets(["Ruby Hall Clinic"])
    assert snippets == [] and status.startswith("unavailable") and "only 1 of 5" in status


def test_two_working_searches_are_enough_to_call_it_a_finding(monkeypatch):
    marketing = result("Ruby Hall Clinic Pune", "A premier multi-specialty hospital in Pune.", "https://x/pune")
    fake_ddgs(monkeypatch, lambda n, q: [marketing] if n <= 2 else (_ for _ in ()).throw(NoResults("none")))
    snippets, status = we.search_text_snippets(["Ruby Hall Clinic"])
    assert snippets == [] and status == "ok: nothing relevant in 2 results from 2 working search(es)"


# ── fetch_web_evidence: sources and statuses ─────────────────────────────

def make_input(osm_ref="W53098668", name="Ruby Hall Clinic"):
    return WebEvidenceInput(location_id="loc_x", location_name=name, latitude=18.53, longitude=73.87, osm_ref=osm_ref)


@pytest.fixture
def world(monkeypatch):
    state = {
        "object": {"extratags": {"wheelchair": "yes", "website": "https://x", "opening_hours": "24/7"},
                   "namedetails": {"name": "Ruby Hall Clinic", "alt_name": "Ruby Clinic Sassoon"}},
        # photos geotagged near the place (the input is at 18.53, 73.87)
        "near": [we.CommonsFile("https://upload.wikimedia.org/x/Ruby_Hall_Clinic.JPG", "File:Ruby_Hall_Clinic.JPG",
                                18.5301, 73.8701)],
        "images": [],                  # name-search results: CommonsFile or plain URL strings
        "category_images": None, "category_calls": [], "near_calls": [], "near_radii": [],
        "lookups": [], "reverse_calls": 0, "image_queries": [],
    }

    def lookup(ref):
        state["lookups"].append(ref)
        if isinstance(state["object"], Exception):
            raise state["object"]
        return state["object"]

    def reverse(lat, lon):
        state["reverse_calls"] += 1
        return {"wheelchair": "no"}

    def as_file(item):
        if isinstance(item, we.CommonsFile):
            return item
        return we.CommonsFile(item, "File:" + item.rsplit("/", 1)[-1])

    def images(name, max_results=10):
        state["image_queries"].append(name)
        if isinstance(state["images"], Exception):
            raise state["images"]
        return [as_file(i) for i in state["images"]]

    def near(lat, lon, radius_m=300, max_results=30):
        state["near_calls"].append((lat, lon))
        state["near_radii"].append(radius_m)
        if isinstance(state["near"], Exception):
            raise state["near"]
        return state["near"]

    def category_images(category, max_results=20):
        state["category_calls"].append(category)
        if isinstance(state["category_images"], Exception):
            raise state["category_images"]
        return state["category_images"] or []

    monkeypatch.setattr(we, "_commons_category_images", category_images)
    monkeypatch.setattr(we, "_lookup_object", lookup)
    monkeypatch.setattr(we, "_reverse_geocode_tags", reverse)
    monkeypatch.setattr(we, "_search_commons_files", images)
    monkeypatch.setattr(we, "_commons_files_near", near)
    monkeypatch.setattr(we, "_ddgs_text", lambda q, n: [GOOD])
    return state


def test_tags_are_looked_up_by_osm_id_never_by_coordinates(world):
    out = we.fetch_web_evidence(make_input())
    assert world["lookups"] == ["W53098668"] and world["reverse_calls"] == 0
    assert [(t.key, t.value) for t in out.osm_tags] == [("wheelchair", "yes")]      # only accessibility tags kept
    assert out.source_status["osm"] == "ok (looked up W53098668)"


def test_without_an_osm_id_coordinates_are_the_fallback(world):
    out = we.fetch_web_evidence(make_input(osm_ref=None))
    assert world["lookups"] == [] and world["reverse_calls"] == 1
    assert "coordinates" in out.source_status["osm"] and out.osm_tags[0].value == "no"


def test_unknown_osm_object_is_reported_and_does_not_fall_back_to_coordinates(world):
    world["object"] = None
    out = we.fetch_web_evidence(make_input())
    assert out.osm_tags == [] and out.source_status["osm"].startswith("unavailable")
    assert world["reverse_calls"] == 0               # coordinates could return a neighbouring object


def test_nominatim_failure_is_unavailable_and_other_sources_still_run(world):
    world["object"] = ConnectionError("nominatim down")
    out = we.fetch_web_evidence(make_input())
    assert out.source_status["osm"].startswith("unavailable") and "nominatim down" in out.source_status["osm"]
    assert out.source_status["web_text"] == "ok" and out.text_snippets and out.image_urls


def test_image_failure_is_unavailable_and_text_still_works(world):
    world["near"] = TimeoutError("commons timeout")
    out = we.fetch_web_evidence(make_input())
    assert out.source_status["images"].startswith("unavailable") and out.image_urls == []
    assert out.source_status["web_text"] == "ok"


def test_no_images_found_is_not_a_failure(world):
    world["near"] = []
    out = we.fetch_web_evidence(make_input())
    assert out.source_status["images"].startswith("ok") and not out.source_status["images"].startswith("unavailable")


def test_alternative_names_are_searched_and_used_for_images(world):
    world["near"] = []
    we.fetch_web_evidence(make_input())
    assert world["image_queries"] == ["Ruby Hall Clinic", "Ruby Clinic Sassoon"]


def test_input_name_with_city_word_is_cleaned(world, monkeypatch):
    queries = []
    monkeypatch.setattr(we, "_ddgs_text", lambda q, n: queries.append(q) or [])
    we.fetch_web_evidence(make_input(name="Ruby Hall Clinic Pune"))
    assert all("Pune Pune" not in q for q in queries)


# ── images ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("url,names,expected", [
    ("https://u/x/Ruby_Hall_Clinic.JPG?utm_source=commons", ["Ruby Hall Clinic"], True),
    ("https://u/x/Ruby_Hall_Clinic_entrance.png", ["Ruby Hall Clinic"], True),
    ("https://u/x/Illuminated_signage_of_Ruby_Hall_Clinic_metro_station_in_Pune.jpg", ["Ruby Hall Clinic"], False),
    ("https://u/x/Phoenix_Avenue_of_Stars_logos.png", ["Phoenix Avenue of Stars"], False),
    ("https://u/x/Minister_at_the_Inauguration_Ruby_Hall.jpg", ["Ruby Hall Clinic"], False),
    ("https://u/x/Ruby_Hall_floorplan.svg", ["Ruby Hall Clinic"], False),
    ("https://u/x/Ruby_Hall_brochure.pdf", ["Ruby Hall Clinic"], False),
    ("https://u/x/Unrelated_Temple_Pune.jpg", ["Ruby Hall Clinic"], False),         # name search: must match the name
    ("https://u/x/Unrelated_Temple_Pune.jpg", None, True),                          # category member: trusted
])
def test_image_usability(url, names, expected):
    assert we._is_usable_image(url, names) is expected


def test_the_places_own_commons_category_is_preferred(world):
    world["object"]["extratags"]["wikimedia_commons"] = "Category:Ruby Hall Clinic (Pune)"
    world["category_images"] = ["https://u/x/Front_view.jpg", "https://u/x/Entrance.JPG", "https://u/x/Logo.png"]
    out = we.fetch_web_evidence(make_input())
    assert world["category_calls"] == ["Category:Ruby Hall Clinic (Pune)"]
    assert out.image_urls[:2] == ["https://u/x/Front_view.jpg", "https://u/x/Entrance.JPG"]   # logo filtered out
    assert out.image_urls[2:] == ["https://upload.wikimedia.org/x/Ruby_Hall_Clinic.JPG"]     # then the rest, ranked
    assert out.source_status["images"] == (
        "ok (3 kept: 2 from its Commons category, 1 named, taken at or near it)")


def test_a_full_category_needs_nothing_else(world):
    world["object"]["extratags"]["wikimedia_commons"] = "Category:Ruby Hall Clinic (Pune)"
    world["category_images"] = [f"https://u/x/View_{i}.jpg" for i in range(7)]
    out = we.fetch_web_evidence(make_input())
    assert len(out.image_urls) == we.MAX_IMAGES and world["near_calls"] == [] and world["image_queries"] == []


def test_empty_category_falls_back_to_photos_taken_at_the_place(world):
    world["object"]["extratags"]["wikimedia_commons"] = "Category:Ruby Hall Clinic (Pune)"
    world["category_images"] = []
    out = we.fetch_web_evidence(make_input())
    assert world["near_calls"] == [(18.53, 73.87)]
    assert out.image_urls == ["https://upload.wikimedia.org/x/Ruby_Hall_Clinic.JPG"]
    assert out.source_status["images"] == "ok (1 kept: 1 named, taken at or near it)"


def test_no_nearby_photos_falls_back_to_a_pune_only_name_search(world):
    world["near"] = []
    world["images"] = ["https://u/x/Ruby_Hall_Clinic_Pune.jpg"]
    out = we.fetch_web_evidence(make_input())
    assert out.image_urls == ["https://u/x/Ruby_Hall_Clinic_Pune.jpg"]
    assert out.source_status["images"] == "ok (1 kept: 1 named, found by name, in Pune)"


def test_without_coordinates_there_is_no_geosearch(world, monkeypatch):
    world["images"] = ["https://u/x/Ruby_Hall_Clinic_Pune.jpg"]
    inp = WebEvidenceInput(location_id="loc_x", location_name="Ruby Hall Clinic", latitude=0, longitude=0,
                           osm_ref="W1")
    out = we.fetch_web_evidence(inp)
    assert world["near_calls"] == [] and out.image_urls == ["https://u/x/Ruby_Hall_Clinic_Pune.jpg"]


def test_commons_file_links_are_not_treated_as_categories(world):
    world["object"]["extratags"]["wikimedia_commons"] = "File:Ruby_Hall.jpg"
    we.fetch_web_evidence(make_input())
    assert world["category_calls"] == []


def test_name_search_results_that_do_not_match_the_name_are_dropped(world):
    world["near"] = []
    world["images"] = ["https://u/x/Illuminated_signage_of_Ruby_Hall_Clinic_metro_station_Pune.jpg",
                       "https://u/x/Some_Other_Hospital_Pune.jpg", "https://u/x/Ruby_Hall_Clinic_2_Pune.jpg"]
    out = we.fetch_web_evidence(make_input())
    assert out.image_urls == ["https://u/x/Ruby_Hall_Clinic_2_Pune.jpg"]


def test_only_junk_images_means_none_found_not_a_failure(world):
    world["near"] = []
    world["images"] = ["https://u/x/Ruby_Hall_Clinic_metro_station_Pune.jpg"]
    out = we.fetch_web_evidence(make_input())
    assert out.image_urls == [] and out.source_status["images"].startswith("ok: no usable photos")


def test_category_lookup_failure_is_reported(world):
    world["object"]["extratags"]["wikimedia_commons"] = "Category:Ruby Hall Clinic (Pune)"
    world["category_images"] = TimeoutError("commons down")
    out = we.fetch_web_evidence(make_input())
    assert out.source_status["images"].startswith("unavailable")


def test_osm_own_name_is_searched_when_our_name_differs(world):
    """Curated name 'Phoenix Marketcity'; OSM's name is 'Phoenix Avenue of Stars'."""
    world["object"]["namedetails"] = {"name": "Phoenix Avenue of Stars", "alt_name": "Phoenix Marketcity"}
    world["near"] = []
    we.fetch_web_evidence(make_input(name="Phoenix Marketcity"))
    assert world["image_queries"] == ["Phoenix Marketcity", "Phoenix Avenue of Stars"]


# ── where the photo was taken ────────────────────────────────────────────

PLACE = (18.5308, 73.8752)              # Jehangir Hospital


def north(metres):
    return PLACE[0] + metres / 111_195, PLACE[1]


def cf(name, metres=None):
    lat, lon = north(metres) if metres is not None else (None, None)
    return we.CommonsFile(f"https://u/x/{name}", f"File:{name}", lat, lon)


def test_distance():
    assert we.distance_m(*PLACE, *north(250)) == pytest.approx(250, abs=1)
    assert we.distance_m(18.52, 73.85, 18.52, 73.85) == 0


def test_point_places_keep_photos_taken_right_there_nearest_first():
    files = [cf("Street_view.jpg", 35), cf("Lobby.jpg", 10), cf("Jehangir_Hospital_gate.jpg", 250),
             cf("Neighbouring_society.jpg", 80), cf("No_geotag.jpg"), cf("Area_map.jpg", 5)]
    assert we.photos_near(files, *PLACE, ["Jehangir Hospital"]) == [
        "https://u/x/Lobby.jpg", "https://u/x/Street_view.jpg", "https://u/x/Jehangir_Hospital_gate.jpg"]


def test_point_boundaries():
    assert we.photos_near([cf("A.jpg", 39)], *PLACE, ["Jehangir Hospital"]) == ["https://u/x/A.jpg"]
    assert we.photos_near([cf("A.jpg", 45)], *PLACE, ["Jehangir Hospital"]) == []
    assert we.photos_near([cf("Jehangir_Hospital_A.jpg", 310)], *PLACE, ["Jehangir Hospital"]) == []


def box(half_m):
    """An outline of +-half_m metres around PLACE, as Nominatim gives it."""
    d = half_m / 111_195
    return [str(PLACE[0] - d), str(PLACE[0] + d), str(PLACE[1] - d), str(PLACE[1] + d)]


def test_outlined_places_keep_photos_taken_inside_the_outline():
    campus = we.parse_bbox(box(400))
    files = [cf("Main_building.jpg", 380), cf("Gate.jpg", 420), cf("Market_outside.jpg", 470),
             cf("Jehangir_Hospital_old_wing.jpg", 600)]
    assert we.photos_near(files, *PLACE, ["Jehangir Hospital"], campus) == [
        "https://u/x/Main_building.jpg", "https://u/x/Gate.jpg", "https://u/x/Jehangir_Hospital_old_wing.jpg"]


def test_a_shop_with_a_tiny_outline_keeps_photos_from_its_doorstep():
    assert we.photos_near([cf("Front.jpg", 38)], *PLACE, ["Jehangir Hospital"], we.parse_bbox(box(10))) == [
        "https://u/x/Front.jpg"]


def test_a_tiny_outline_is_treated_as_a_point():
    assert we._is_point(we.parse_bbox(box(10)), PLACE[0])
    assert not we._is_point(we.parse_bbox(box(100)), PLACE[0])


def test_search_radius_grows_with_the_place():
    assert we.search_radius_m(*PLACE, None) == 300
    assert 310 <= we.search_radius_m(*PLACE, we.parse_bbox(box(10))) <= 316     # 300 + half the 28 m diagonal
    assert we.search_radius_m(*PLACE, we.parse_bbox(box(5000))) == we.MAX_GEO_RADIUS_M


@pytest.mark.parametrize("raw", [None, ["a", "b", "c", "d"], ["1", "2"], ["2", "1", "3", "4"]])
def test_bad_bounding_boxes_are_ignored(raw):
    assert we.parse_bbox(raw) is None


# Real file names from the second benchmark run (Dec 7).
@pytest.mark.parametrize("title, names, expected", [
    ("File:Seasons_Mall,_Pune_03.jpg", ["Seasons Mall"], True),
    ("File:All_Seasons_Pizza_at_Akamwesi_Mall.jpg", ["Seasons Mall"], False),
    ("File:College_of_Engineering,_Pune_Auditorium_(Stage_View).jpg", ["College of Engineering Pune"], True),
    ("File:Steam_Technology_Centre_at_College_of_Engineering_Pune.jpg", ["College of Engineering Pune"], True),
    ("File:AISSMS_College_of_Engineering,_Pune.jpg", ["College of Engineering Pune"], False),
    ("File:Bharati_vidyapeeth_college_of_engineering_pune.jpg", ["College of Engineering Pune"], False),
    ("File:Coffee_Good_Luck_in_Pune_(2025).jpg", ["Cafe Good Luck"], True),
    ("File:German_Bakery_Pune.jpg", ["German Bakery"], True),
    ("File:O_Hotel,_Koregaon_Park,_Pune.jpg", ["German Bakery"], False),
    ("File:Ruby_hall_(1).JPG", ["Ruby Hall Clinic"], True),
    ("File:Vaishali_Samant3.jpg", ["Vaishali"], True),          # a name alone cannot tell: geotag/Pune rules decide
    ("File:Vaishali_Express.png", ["Vaishali"], True),
    ("File:Pune_skyline.jpg", ["Pune Hospital"], False),         # nothing distinctive in the name
])
def test_names_this_place(title, names, expected):
    assert we.names_this_place(title, names) is expected


@pytest.mark.parametrize("name, core", [
    ("Ruby Hall Clinic", ["ruby", "hall"]), ("Cafe Good Luck", ["good", "luck"]),
    ("College of Engineering Pune", ["college", "of", "engineering"]), ("Seasons Mall", ["seasons"]),
    ("German Bakery", ["german", "bakery"]), ("Pune Hospital", ["hospital"]),
])
def test_core_name(name, core):
    assert we._core_name(name) == core


def test_name_search_photos_must_be_provably_in_pune():
    files = [
        cf("German_Bakery_Pune.jpg"),                          # no geotag, says Pune: kept
        cf("German_field_bakery_near_Ypres.jpg"),              # no geotag, no Pune: dropped
        cf("German_Bakery_Koregaon_Park.jpg", 900),            # geotagged 0.9 km away: kept
        cf("German_Bakery_Berlin.jpg", 6_000_000),             # geotagged in Europe: dropped
        cf("Pune_skyline.jpg"),                                # Pune but not the place's name: dropped
        cf("Little_German_Bakery_Pune.jpg"),                   # another bakery's name: dropped
    ]
    assert we.photos_by_name(files, *PLACE, ["German Bakery"]) == [
        "https://u/x/German_Bakery_Pune.jpg", "https://u/x/German_Bakery_Koregaon_Park.jpg"]


def test_name_search_two_km_boundary_and_old_city_name():
    assert we.photos_by_name([cf("Vaishali_Hotel.jpg", 1990)], *PLACE, ["Vaishali"]) == ["https://u/x/Vaishali_Hotel.jpg"]
    assert we.photos_by_name([cf("Vaishali_Express.jpg", 2100)], *PLACE, ["Vaishali"]) == []
    assert we.photos_by_name([cf("Vaishali_Poona_1960.jpg")], *PLACE, ["Vaishali"]) == ["https://u/x/Vaishali_Poona_1960.jpg"]


def test_without_place_coordinates_only_the_city_name_counts():
    files = [cf("Seasons_Mall_Pune.jpg"), cf("Seasons_Mall_Macau.jpg", 100)]
    assert we.photos_by_name(files, None, None, ["Seasons Mall"]) == ["https://u/x/Seasons_Mall_Pune.jpg"]


def test_commons_files_parses_urls_titles_geotags_and_keeps_api_order(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"query": {"pages": {
                "2": {"index": 2, "title": "File:B.jpg", "imageinfo": [{"url": "https://u/B.jpg?utm_source=x"}]},
                "1": {"index": 1, "title": "File:A.jpg", "imageinfo": [{"url": "https://u/A.jpg"}],
                      "coordinates": [{"lat": 18.5, "lon": 73.8}]},
                "3": {"index": 3, "title": "File:C.jpg"}}}}

    seen = {}
    monkeypatch.setattr(we.requests, "get", lambda url, params, **k: seen.update(params) or Response())
    files = we._commons_files({"generator": "geosearch"})
    assert [(f.title, f.url, f.lat) for f in files] == [("File:A.jpg", "https://u/A.jpg", 18.5),
                                                       ("File:B.jpg", "https://u/B.jpg", None)]
    assert seen["prop"] == "imageinfo|coordinates" and seen["generator"] == "geosearch"


# ── pages to read in full ────────────────────────────────────────────────

def test_relevant_result_pages_are_remembered(monkeypatch):
    other = result("Ruby Hall Clinic Pune visitor guide", "Ramps at the main gate of Ruby Hall Clinic, Pune.",
                   "https://guide.example/ruby-hall")
    noise = result("Pune Metro", "Lifts at metro stations in Pune.", "https://metro.example/")
    no_href = result("Ruby Hall Clinic Pune", "Wheelchair available at Ruby Hall Clinic Pune.", "")
    fake_ddgs(monkeypatch, lambda n, q: [GOOD, other, noise, no_href, GOOD])
    snippets, urls, status = we.search_text_results(["Ruby Hall Clinic"])
    assert urls == ["https://example.org/pune/ruby-hall", "https://guide.example/ruby-hall"]
    assert status == "ok" and len(snippets) == 3


def test_at_most_six_pages_are_remembered(monkeypatch):
    many = [result("Ruby Hall Clinic Pune", f"Ramp number {i} at Ruby Hall Clinic Pune.", f"https://s{i}.example/")
            for i in range(10)]
    fake_ddgs(monkeypatch, lambda n, q: many)
    _, urls, _ = we.search_text_results(["Ruby Hall Clinic"])
    assert urls == [f"https://s{i}.example/" for i in range(we.MAX_SOURCE_URLS)]


def test_pages_are_kept_even_when_the_status_is_nothing(monkeypatch):
    fake_ddgs(monkeypatch, lambda n, q: [])
    assert we.search_text_results(["Ruby Hall Clinic"])[1] == []


def test_fetch_web_evidence_reports_the_pages(world):
    out = we.fetch_web_evidence(make_input())
    assert out.source_urls == ["https://example.org/pune/ruby-hall"]


def test_the_osm_outline_decides_which_nearby_photos_count(world):
    d = 400 / 111_195                                   # a campus of +-400 m around the input point
    world["object"]["boundingbox"] = [str(18.53 - d), str(18.53 + d), str(73.87 - d), str(73.87 + d)]
    world["near"] = [we.CommonsFile("https://u/x/Library.jpg", "File:Library.jpg", 18.53 + 350 / 111_195, 73.87)]
    out = we.fetch_web_evidence(make_input())
    assert out.image_urls == ["https://u/x/Library.jpg"]            # 350 m away but inside the campus
    assert world["near_radii"][0] > 600                              # search covers the whole campus


def at(name, metres_north):
    return we.CommonsFile(f"https://u/x/{name}", f"File:{name}", 18.53 + metres_north / 111_195, 73.87)


def test_named_photos_outrank_unnamed_photos_at_the_place(world):
    """Third benchmark run: two unnamed photos at Seasons Mall's map point hid
    five photos called "Seasons_Mall,_Pune_0n"."""
    world["near"] = [at("Fish_&_Wine.jpg", 10), at("Picture_In_A_Picture.jpeg", 20)]
    world["images"] = [f"https://u/x/Seasons_Mall,_Pune_0{i}.jpg" for i in range(1, 6)]
    out = we.fetch_web_evidence(make_input(name="Seasons Mall"))
    assert out.image_urls == [f"https://u/x/Seasons_Mall,_Pune_0{i}.jpg" for i in range(1, 6)]
    assert out.source_status["images"] == "ok (5 kept: 5 named, found by name, in Pune)"


def test_unnamed_photos_at_the_place_still_fill_up_the_list_last(world):
    world["near"] = [at("O_Hotel,_Koregaon_Park,_Pune.jpg", 15), at("German_Bakery_front.jpg", 30)]
    world["images"] = ["https://u/x/German_Bakery_Pune.jpg"]
    out = we.fetch_web_evidence(make_input(name="German Bakery"))
    assert out.image_urls == ["https://u/x/German_Bakery_front.jpg", "https://u/x/German_Bakery_Pune.jpg",
                              "https://u/x/O_Hotel,_Koregaon_Park,_Pune.jpg"]
    assert out.source_status["images"] == ("ok (3 kept: 1 named, taken at or near it, "
                                           "1 named, found by name, in Pune, 1 unnamed, taken at the place)")


def test_the_same_photo_found_twice_is_kept_once(world):
    world["near"] = [at("German_Bakery_Pune.jpg", 15)]
    world["images"] = [we.CommonsFile("https://u/x/German_Bakery_Pune.jpg", "File:German_Bakery_Pune.jpg")]
    out = we.fetch_web_evidence(make_input(name="German Bakery"))
    assert out.image_urls == ["https://u/x/German_Bakery_Pune.jpg"]


# ── full text: result pages + official website ───────────────────────────

def test_full_text_sentences_keep_their_source_url_and_heading(monkeypatch):
    from app.agents.page_evidence import Excerpt, PageEvidence
    from app.agents.website_evidence import Sentence, WebsiteEvidence
    monkeypatch.setattr(we, "_read_pages", lambda urls, names: PageEvidence(
        excerpts=[Excerpt("Ramps at the main gate of the mall.", "https://p.example/", "Facilities", True)],
        status="ok (1 of 1 pages read)"))
    monkeypatch.setattr(we, "_website_evidence", lambda tags, names: WebsiteEvidence(
        website="https://mall.example/", found_via="osm",
        sentences=[Sentence("Lifts to every floor.", "https://mall.example/facilities", True)], status="ok"))
    status = {}
    out = we.full_text_sentences(["https://p.example/"], {}, ["Mall"], status)
    assert [(s.source, s.url, s.context) for s in out] == [
        ("result page", "https://p.example/", "Facilities"), ("official website", "https://mall.example/facilities", "")]
    assert status == {"result_pages": "ok (1 of 1 pages read)", "website": "ok"}


def test_unreadable_pages_or_website_are_noted_but_never_unavailable(monkeypatch):
    from app.agents.website_evidence import WebsiteEvidence
    monkeypatch.setattr(we, "_read_pages", lambda urls, names: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(we, "_website_evidence", lambda tags, names: WebsiteEvidence(
        website=None, found_via="none", status="unavailable: SSLError: bad certificate"))
    status = {}
    assert we.full_text_sentences([], {}, ["Mall"], status) == []
    assert status == {"result_pages": "not read: RuntimeError: boom", "website": "not read: SSLError: bad certificate"}
    assert not any(v.startswith("unavailable") for v in status.values())


def test_fetch_includes_full_text_unless_asked_not_to(monkeypatch):
    from app.agents.contracts import EvidenceSentence
    calls = []
    monkeypatch.setattr(we, "full_text_sentences", lambda urls, tags, names, status, photos=None: calls.append(names) or
                        [EvidenceSentence(text="Lifts to every floor.", source="official website")])
    monkeypatch.setattr(we, "_lookup_object", lambda ref: None)
    monkeypatch.setattr(we, "_ddgs_text", lambda q, n: [])
    monkeypatch.setattr(we, "_commons_files_near", lambda *a, **k: [])
    monkeypatch.setattr(we, "_search_commons_files", lambda *a, **k: [])
    assert [s.text for s in we.fetch_web_evidence(make_input()).sentences] == ["Lifts to every floor."]
    assert we.fetch_web_evidence(make_input(), full_text=False).sentences == [] and len(calls) == 1


def test_the_official_websites_photos_follow_the_commons_photos(monkeypatch):
    from app.agents.website_evidence import Photo, WebsiteEvidence
    monkeypatch.setattr(we, "MAX_WEBSITE_PHOTOS", 2)
    monkeypatch.setattr(we, "_website_evidence", lambda tags, names: WebsiteEvidence(
        website="https://mall.example/", found_via="osm", status="ok",
        photos=[Photo(f"https://mall.example/p{i}.jpg", "entrance", "https://mall.example/") for i in range(3)]))
    monkeypatch.setattr(we, "_lookup_object", lambda ref: None)
    monkeypatch.setattr(we, "_ddgs_text", lambda q, n: [])
    monkeypatch.setattr(we, "_commons_files_near", lambda *a, **k: [])
    monkeypatch.setattr(we, "_search_commons_files", lambda *a, **k: [])
    out = we.fetch_web_evidence(make_input())
    assert out.image_urls == ["https://mall.example/p0.jpg", "https://mall.example/p1.jpg"]
    assert out.source_status["images"].endswith("2 from the official website")
    assert we.fetch_web_evidence(make_input(), full_text=False).image_urls == []


# ── photos from a web image search ───────────────────────────────────────

def img(title, image="https://news.example/photos/entrance.jpg", page="https://news.example/pune/story", w=1200, h=800):
    return {"title": title, "image": image, "url": page, "width": str(w), "height": str(h), "source": "news.example"}


def search_photos(results, names=("Phoenix Marketcity",), allowed=lambda url: True):
    queries = []
    kept, dropped = we.search_photos(list(names), search=lambda q: queries.append(q) or results, allowed=allowed)
    return kept, dropped, queries


def test_image_search_keeps_only_photos_that_name_the_place_in_pune():
    kept, dropped, queries = search_photos([
        img("Phoenix Marketcity Pune entrance ramp", "https://a.example/1.jpg"),
        img("Main gate of Phoenix Marketcity, Viman Nagar", "https://b.example/2.jpg",
            page="https://b.example/pune-malls"),                           # Pune only in the address
        img("Phoenix Marketcity Mumbai Kurla entrance", "https://c.example/3.jpg",
            page="https://c.example/mumbai"),                               # the Mumbai mall
        img("Phoenix Marketcity Bangalore", "https://d.example/pune/4.jpg"),  # another city named in the title
        img("Hotels near Phoenix Marketcity Pune", "https://e.example/5.jpg"),  # another place nearby
        img("Best malls in Pune", "https://f.example/6.jpg"),                 # does not name it
        img("Phoenix Marketcity Pune", "https://g.example/7.jpg", page="https://g.example/x"),
    ])
    assert queries == ["Phoenix Marketcity Pune entrance"]
    assert kept == ["https://a.example/1.jpg", "https://b.example/2.jpg", "https://g.example/7.jpg"]
    assert dropped == {"not shown to be in Pune": 2, "title does not name the place": 2}


def test_image_search_skips_forbidden_sites_logos_thumbnails_and_robots():
    kept, dropped, _ = search_photos([
        img("Phoenix Marketcity Pune", "https://b.zmtcdn.com/x.jpg", page="https://www.zomato.com/pune/phoenix"),
        img("Phoenix Marketcity Pune", "https://media-cdn.tripadvisor.com/y.jpg"),
        img("Phoenix Marketcity Pune logo", "https://a.example/logo-blue.png"),
        img("Phoenix Marketcity Pune", "https://a.example/icon.svg"),
        img("Phoenix Marketcity Pune", "https://a.example/small.jpg", w=150, h=150),
        img("Phoenix Marketcity Pune", "https://private.example/z.jpg"),
        img("Phoenix Marketcity Pune", "data:image/png;base64,xx"),
    ], allowed=lambda url: "private" not in url)
    assert kept == []
    assert dropped == {"site does not allow automated access": 2, "logo, map or poster": 2, "too small": 1,
                       "robots.txt": 1}


def test_image_search_keeps_at_most_six_and_no_duplicates():
    results = [img("Phoenix Marketcity Pune", f"https://a.example/{i % 8}.jpg") for i in range(20)]
    kept, _, _ = search_photos(results)
    assert len(kept) == we.MAX_SEARCH_PHOTOS == 6 and len(set(kept)) == 6


def test_search_photos_follow_website_photos_up_to_the_image_agents_limit(monkeypatch):
    from app.agents.website_evidence import Photo, WebsiteEvidence
    monkeypatch.setattr(we, "_website_evidence", lambda tags, names: WebsiteEvidence(
        website="https://mall.example/", found_via="osm", status="ok",
        photos=[Photo(f"https://mall.example/p{i}.jpg", "entrance", "https://mall.example/") for i in range(2)]))
    monkeypatch.setattr(we, "_lookup_object", lambda ref: None)
    monkeypatch.setattr(we, "_ddgs_text", lambda q, n: [])
    monkeypatch.setattr(we, "_commons_files_near", lambda *a, **k: [])
    monkeypatch.setattr(we, "_search_commons_files", lambda *a, **k: [])
    monkeypatch.setattr(we, "_image_allowed", lambda url: True)
    monkeypatch.setattr(we, "_image_search", lambda q: [img("Ruby Hall Clinic Pune", f"https://n.example/{i}.jpg")
                                                         for i in range(3)] + [img("Some other place Pune")])
    out = we.fetch_web_evidence(make_input())
    assert out.image_urls == ["https://mall.example/p0.jpg", "https://mall.example/p1.jpg",
                              "https://n.example/0.jpg", "https://n.example/1.jpg", "https://n.example/2.jpg"]
    assert out.source_status["image_search"] == "ok: 3 photos naming the place (dropped: 1 title does not name the place)"
    assert "image_search" not in we.fetch_web_evidence(make_input(), full_text=False).source_status


def test_a_failing_image_search_is_noted_not_fatal(monkeypatch):
    monkeypatch.setattr(we, "_lookup_object", lambda ref: None)
    monkeypatch.setattr(we, "_ddgs_text", lambda q, n: [])
    monkeypatch.setattr(we, "_commons_files_near", lambda *a, **k: [])
    monkeypatch.setattr(we, "_search_commons_files", lambda *a, **k: [])
    monkeypatch.setattr(we, "_image_search", lambda q: (_ for _ in ()).throw(RuntimeError("quota")))
    out = we.fetch_web_evidence(make_input())
    assert out.source_status["image_search"] == "not searched: RuntimeError: quota"
    assert out.image_urls == []


def test_each_phase_is_reported_for_the_live_timeline(monkeypatch):
    monkeypatch.setattr(we, "_lookup_object", lambda ref: None)
    monkeypatch.setattr(we, "_ddgs_text", lambda q, n: [])
    monkeypatch.setattr(we, "_commons_files_near", lambda *a, **k: [])
    monkeypatch.setattr(we, "_search_commons_files", lambda *a, **k: [])
    said = []
    we.fetch_web_evidence(make_input(), progress=said.append)
    assert [m[:3] for m in said] == ["1/5", "2/5", "3/5", "4/5", "5/5"]
    said.clear()
    we.fetch_web_evidence(make_input(), full_text=False, progress=said.append)
    assert [m[:3] for m in said] == ["1/5", "2/5", "4/5"]
