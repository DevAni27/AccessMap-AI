"""Building, pre-labelling and importing the text model's labelled sentences."""

import csv
import io
import random

import pytest

from app.ml import text_dataset as td


def dump(key="amanora", name="Amanora Mall", snippets=(), excerpts=(), site=()):
    return {"key": key, "name": name, "category": "mall",
            "evidence": {"text_snippets": list(snippets)},
            "result_pages": {"excerpts": [{"text": t, "url": "https://p.example/", "heading": "Facilities",
                                           "mentions_access": a} for t, a in excerpts]},
            "official_website": {"sentences": [{"text": t, "url": "https://site.example/", "mentions_access": a}
                                               for t, a in site]}}


def test_candidates_keep_sources_urls_and_context():
    items = td.sentences_from_dump(dump(
        snippets=["Amanora Mall — wheelchair accessible entrance and lifts"],
        excerpts=[("Special restrooms for the handicapped: West Block.", True)],
        site=[("Basement parking on both blocks of the mall.", False)]), "test", random.Random(1))
    by_source = {i.source: i for i in items}
    assert set(by_source) == {"search snippet", "result page", "official website"}
    assert by_source["result page"].url == "https://p.example/" and by_source["result page"].context == "Facilities"
    assert all(i.split == "test" and i.place_name == "Amanora Mall" for i in items)


def test_accessibility_sentences_come_first_and_each_place_is_capped(monkeypatch):
    monkeypatch.setattr(td, "MAX_PER_PLACE", 2)
    monkeypatch.setattr(td, "NEGATIVES_PER_PLACE", 0)
    items = td.sentences_from_dump(dump(
        site=[("Parking for 500 cars in the basement levels.", False)],
        excerpts=[("Our floors host many brands and shops.", False), ("Ramps at every entrance of the mall.", True)]),
        "train", random.Random(1))
    assert [i.text for i in items] == ["Ramps at every entrance of the mall.", "Our floors host many brands and shops."]


def test_a_few_ordinary_sentences_are_added_as_negatives(monkeypatch):
    monkeypatch.setattr(td, "NEGATIVES_PER_PLACE", 2)
    items = td.sentences_from_dump(dump(site=[(f"Opening offer number {i} on all fashion brands.", False)
                                              for i in range(5)]), "train", random.Random(3))
    assert len(items) == 2 and not any(td.CANDIDATE_WORDS.search(i.text) for i in items)


def test_too_short_too_long_and_duplicate_sentences_are_skipped():
    items = td.sentences_from_dump(dump(excerpts=[("Lift.", True), ("x lift " * 100, True),
                                                  ("The lift is near gate 2 of the mall.", True),
                                                  ("the LIFT is near gate 2 of the mall.", True)]),
                                   "train", random.Random(1))
    assert [i.text for i in items] == ["The lift is near gate 2 of the mall."]


def test_a_sentence_shared_by_two_places_is_kept_once():
    shared = "Best wheelchair accessible restaurants in Hadapsar near the mall."
    pool = td.build_pool([(dump(snippets=[shared]), "train"),
                          (dump(key="seasons", name="Seasons Mall", snippets=[shared]), "test")])
    assert [(i.place_key, i.split) for i in pool] == [("amanora", "train")]


def test_ids_are_stable():
    a = td.sentences_from_dump(dump(snippets=["Ramps at the gate of the mall."]), "train", random.Random(1))
    b = td.sentences_from_dump(dump(snippets=["Ramps at the gate of the mall."]), "train", random.Random(9))
    assert a[0].id == b[0].id and len(a[0].id) == 10


@pytest.mark.parametrize("raw, expected", [
    ({"about_place": True, "features": {"ramp": "present", "lift_or_elevator_sign": "absent"}},
     {"about": True, "features": {"ramp": "present", "lift_or_elevator_sign": "absent"}}),
    ({"about_place": False, "features": {"ramp": "present"}}, {"about": False, "features": {}}),
    ({"about_place": True, "features": {"warp_drive": "present", "ramp": "maybe"}}, {"about": True, "features": {}}),
    ({"about_place": "yes", "features": {}}, {"about": False, "features": {}}),
    ({"about_place": True, "features": "ramp"}, {"about": True, "features": {}}),
    ("nonsense", {"about": False, "features": {}}),
])
def test_prelabels_are_cleaned(raw, expected):
    assert td.clean_prelabel(raw) == expected


def items_for_sheet():
    return td.sentences_from_dump(dump(excerpts=[("Special restrooms for the handicapped: West Block.", True),
                                                 ("Ramps at every entrance of the mall.", True)]),
                                  "test", random.Random(1))


def test_sheet_round_trip_with_prelabels():
    items = items_for_sheet()
    pre = {items[0].id: {"about": True, "features": {"accessible_toilet_sign": "present"}}}
    text = td.to_sheet(items, pre)
    rows = list(csv.DictReader(io.StringIO(text)))
    assert rows[0]["ABOUT"] == "Y" and rows[0]["TOILET"] == "P" and rows[0]["RAMP"] == ""
    assert rows[1]["ABOUT"] == ""                               # no pre-label: the person decides
    labels = td.read_sheet(_fill(text))
    assert labels[items[0].id] == {"about": True, "labels": {**{k: "not_stated" for k in td.SHEET_COLUMNS},
                                                             "accessible_toilet_sign": "present"}}


def _fill(text):
    """Mark every row without an ABOUT value as N (as a person would)."""
    rows = list(csv.reader(io.StringIO(text)))
    about = rows[0].index("ABOUT")
    for r in rows[1:]:
        r[about] = r[about] or "N"
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    return buf.getvalue()


def sheet(*rows):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(td.SHEET_HEADER)
    for r in rows:
        w.writerow(r)
    return buf.getvalue()


def row(id_, about, **cols):
    return [id_, "test", "P", "result page", "s", "", about] + [cols.get(c, "") for c in td.SHEET_COLUMNS.values()] + [""]


def test_lowercase_and_spaces_are_accepted():
    labels = td.read_sheet(sheet(row("a", " y ", RAMP="p ", LIFT=" a")))
    assert labels["a"]["labels"]["ramp"] == "present" and labels["a"]["labels"]["lift_or_elevator_sign"] == "absent"


def test_features_of_sentences_not_about_the_place_are_ignored():
    labels = td.read_sheet(sheet(row("a", "N", RAMP="P")))
    assert labels["a"] == {"about": False, "labels": {k: "not_stated" for k in td.SHEET_COLUMNS}}


def test_bad_cells_are_all_reported_with_excel_row_numbers():
    with pytest.raises(td.SheetError) as e:
        td.read_sheet(sheet(row("a", "Y", RAMP="yes"), row("b", "", LIFT="P"), row("c", "Y")))
    assert "row 2: RAMP must be P, A or empty, not 'YES'" in str(e.value)
    assert "row 3: ABOUT must be Y or N, not ''" in str(e.value)


def test_missing_columns_are_reported():
    with pytest.raises(td.SheetError, match="columns missing from the sheet: ABOUT"):
        td.read_sheet("id,place\na,b\n")


def test_excel_byte_order_mark_is_tolerated():
    assert "a" in td.read_sheet("﻿" + sheet(row("a", "N")))


def test_the_optional_train_sheet_skips_unlabelled_rows_but_still_checks_cells():
    text = sheet(row("a", ""), row("b", "Y", RAMP="P"))
    assert set(td.read_sheet(text, require_all=False)) == {"b"}
    with pytest.raises(td.SheetError):
        td.read_sheet(text)
    with pytest.raises(td.SheetError, match="RAMP must be P, A or empty"):
        td.read_sheet(sheet(row("b", "Y", RAMP="x")), require_all=False)
