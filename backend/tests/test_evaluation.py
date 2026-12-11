"""Evaluation metrics (pure functions) and collecting rows from the database."""

import json

import pytest

from app.services import evaluation as ev


def place(key="a", overall=50.0, level="moderate", status=None, sources=None, **kw):
    base = dict(key=key, name=key.title(), category="hospital", overall=overall, confidence=40.0, level=level,
                complete=True, sources=sources or {}, feature_status=status or {}, categories_assessed=3,
                categories_total=7, observations=4, explanations=2, image_observations=0)
    base.update(kw)
    return ev.PlaceResult(**base)


def test_source_outcomes():
    assert ev.source_outcome("ok (looked up W1)") == "found evidence"
    assert ev.source_outcome("ok: nothing relevant in 15 results") == "found nothing"
    assert ev.source_outcome("unavailable: Timeout") == "failed"


def test_coverage_counts_levels_sources_and_means():
    c = ev.coverage([
        place("a", level="high", sources={"osm": "ok", "images": "unavailable: x"}, image_observations=2),
        place("b", level="insufficient", sources={"osm": "ok: no tags", "images": "ok"}, complete=False,
              categories_assessed=0, confidence=0.0),
    ])
    assert c["places"] == 2 and c["complete"] == 1
    assert c["levels"] == {"insufficient": 1, "low": 0, "moderate": 0, "high": 1}
    assert c["sources"]["osm"] == {"found evidence": 1, "found nothing": 1, "failed": 0}
    assert c["sources"]["images"] == {"found evidence": 1, "found nothing": 0, "failed": 1}
    assert c["mean_confidence"] == 20.0 and c["mean_categories_assessed"] == 1.5
    assert c["places_with_image_findings"] == 1
    assert ev.coverage([]) == {"places": 0}


def test_feature_agreement_counts_coverage_accuracy_and_error_types():
    places = [place("a", status={"accessible_entrance": "detected", "accessible_parking_sign": "not_detected",
                                 "accessible_toilet_sign": "uncertain", "lift_or_elevator_sign": "detected"}),
              place("b", status={"accessible_entrance": "not_detected"}),
              place("c", status={"accessible_seating": "not_detected"})]
    reference = {
        "a": {"accessible_entrance": True, "accessible_parking_sign": True, "accessible_toilet_sign": True,
              "accessible_seating": None, "lift_or_elevator_sign": False},
        "b": {"accessible_entrance": False, "ramp": True},       # not a reference feature: ignored
        "c": {"accessible_seating": True},
        "zzz": {"accessible_entrance": True},                     # no assessment: ignored
    }
    a = ev.feature_agreement(places, reference)
    assert a.facts == 6                       # seating null and the non-reference feature are not facts
    assert a.verdicts == 5                    # toilet "uncertain" is no verdict
    assert a.agree == 2                       # a.entrance, b.entrance
    assert a.false_absent == 2 and a.false_present == 1   # a.parking + c.seating / a.lift
    assert ("a", "accessible_toilet_sign", True, "uncertain") in a.rows


def test_unassessed_features_count_as_no_verdict():
    a = ev.feature_agreement([place("a")], {"a": {"accessible_entrance": True}})
    assert (a.facts, a.verdicts, a.agree) == (1, 0, 0)


def test_ranks_average_ties():
    assert ev.ranks([10, 30, 20]) == [1, 3, 2]
    assert ev.ranks([5, 5, 1, 9]) == [2.5, 2.5, 1, 4]


def test_spearman():
    assert ev.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert ev.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert ev.spearman([1, 2], [1, 2]) is None                # too few
    assert ev.spearman([1, 2, 3], [5, 5, 5]) is None          # no variation
    assert ev.spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == pytest.approx(0.8)


def test_score_agreement_maps_ratings_and_filters_by_evidence():
    places = [place("a", overall=80, level="high"), place("b", overall=40, level="insufficient"),
              place("c", overall=55, level="low"), place("d", overall=60)]
    ratings = {"a": 5, "b": 1, "c": 3, "d": None}
    s = ev.score_agreement(places, ratings)
    assert s["n"] == 3 and s["mae"] == pytest.approx((10 + 30 + 5) / 3)
    assert s["spearman"] == pytest.approx(1.0)
    strict = ev.score_agreement(places, ratings, "low")
    assert strict["n"] == 2 and strict["mae"] == pytest.approx(7.5)
    assert ev.score_agreement(places, {})["n"] == 0


def test_invalid_ratings_are_ignored():
    s = ev.score_agreement([place("a"), place("b")], {"a": 7, "b": "4"})
    assert s["n"] == 0


def test_load_ratings(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"places": {"a": {"overall_1to5": 4, "google_maps": {"accessible_entrance": True}}}}))
    overall, reference = ev.load_ratings(p, sheet=None)
    assert overall == {"a": 4} and reference == {"a": {"accessible_entrance": True}}
    assert ev.load_ratings(tmp_path / "missing.json", sheet=None) == ({}, {})


def test_shipped_ratings_template_covers_every_curated_place():
    from app.services.seeding import DEFAULT_FILE, load_entries
    overall, reference = ev.load_ratings()
    keys = {e.key for e in load_entries(DEFAULT_FILE)}
    assert keys <= set(overall)
    assert all(set(r) == set(ev.REFERENCE_FEATURES) for r in reference.values())


def test_collect_reads_the_preferred_assessment(db):
    from app.models import Assessment, Location
    from app.services.seeding import SeedEntry
    db.add(Location(id="loc_evaltest1", osm_ref="N9999999991", name="Eval Place", category="TEST-eval",
                    latitude=18.5, longitude=73.8))
    db.flush()
    report = {"scoring": {"evidence_level": "low", "features": [{"feature": "ramp", "status": "detected"}],
                          "category_scores": [{"assessed": True}, {"assessed": False}]},
              "evidence": {"sources": {"osm": "ok"}},
              "observations": [{"source": "image"}, {"source": "text"}], "explanations": [{}]}
    db.add(Assessment(location_id="loc_evaltest1", overall_score=61, confidence_score=22, complete=True, report=report))
    db.flush()
    entries = [SeedEntry(key="e1", name="Eval Place", category="hospital", query="eval", osm_ref="N9999999991"),
               SeedEntry(key="e2", name="Unpinned", category="hospital", query="x", osm_ref=None)]
    (r,) = ev.collect(db, entries)
    assert (r.key, r.overall, r.level, r.categories_assessed, r.categories_total) == ("e1", 61, "low", 1, 2)
    assert r.feature_status == {"ramp": "detected"} and r.image_observations == 1 and r.explanations == 1


def test_the_excel_sheet_is_read_with_y_n_and_blanks():
    text = ("﻿key,name,category,google_entrance,google_parking,google_restroom,google_seating,google_lift,"
            "overall_1to5,basis\n"
            "ruby_hall,Ruby Hall,hospital,Y,yes,N,,,4,visited\n"
            "lal_mahal,Lal Mahal,tourist_attraction,n,,,,,7,\n"
            ",,,,,,,,,\n")
    overall, reference = ev.read_sheet(text)
    assert overall == {"ruby_hall": 4, "lal_mahal": None}                      # 7 is not a 1-5 rating
    assert reference["ruby_hall"] == {"accessible_entrance": True, "accessible_parking_sign": True,
                                      "accessible_toilet_sign": False, "accessible_seating": None,
                                      "lift_or_elevator_sign": None}
    assert reference["lal_mahal"]["accessible_entrance"] is False


def test_the_sheet_wins_over_the_json_when_it_exists(tmp_path):
    sheet = tmp_path / "r.csv"
    sheet.write_text("key,overall_1to5\nruby_hall,5\n", encoding="utf-8")
    overall, _ = ev.load_ratings(tmp_path / "missing.json", sheet)
    assert overall == {"ruby_hall": 5}


def test_shipped_sheet_lists_every_curated_place():
    import csv
    from app.services.seeding import load_entries
    rows = list(csv.DictReader(ev.RATINGS_SHEET.read_text(encoding="utf-8-sig").splitlines()))
    assert {r["key"] for r in rows} == {e.key for e in load_entries()}


def test_recommendation_quality():
    rows = [{"key": "a", "score": 40, "alternatives": [
                {"score": 70, "distance_km": 2.0, "confidence": 40, "same_category": True},
                {"score": 50, "distance_km": 4.0, "confidence": 20, "same_category": True}]},
            {"key": "b", "score": 55, "alternatives": []}]
    r = ev.recommendation_quality(rows)
    assert (r["low_score_places"], r["places_with_an_alternative"], r["suggestions"]) == (2, 1, 2)
    assert r["share_better"] == 1.0 and r["mean_gain"] == 20 and r["mean_distance_km"] == 3.0
    assert ev.recommendation_quality([])["share_better"] is None


def test_source_outcomes_read_every_status_format():
    assert ev.source_outcome("ok: 6 photos naming the place (dropped: 2 too small)") == "found evidence"
    assert ev.source_outcome("ok: no photo naming the place") == "found nothing"
    assert ev.source_outcome("ok: nothing relevant in 15 results") == "found nothing"
    assert ev.source_outcome("not searched: RuntimeError: quota") == "failed"
    assert ev.source_outcome("unavailable: timeout") == "failed"
    assert ev.source_outcome("ok (5 kept)") == "found evidence"
