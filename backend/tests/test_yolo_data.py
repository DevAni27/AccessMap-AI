"""Merging public detection datasets into our photo-model classes (no network)."""

import pytest

from app.ml import yolo_data as yd


@pytest.mark.parametrize("name, expected", [
    ("Ramp", "ramp"), ("wheelchair_ramp", "ramp"), ("curb-ramp", "ramp"),
    ("Stairs", "stairs"), ("staircase", "stairs"), ("upstairs", "stairs"), ("steps", "stairs"),
    ("Stair-Railing", "handrail"), ("handrail", "handrail"), ("grab bar", "handrail"),
    ("Elevator", "lift"), ("elevator door", "lift"), ("lift", "lift"), ("Escalator", "escalator"),
    ("Disabled Parking Sign", "accessible_parking_sign"), ("handicap-parking", "accessible_parking_sign"),
    ("wheelchair sign", "wheelchair_symbol"), ("Accessible toilet sign", "wheelchair_symbol"),
    ("disabled_logo", "wheelchair_symbol"), ("door", "door"), ("Entrance", "door"),
])
def test_class_names_map_by_rules(name, expected):
    assert yd.map_class(name) == expected


@pytest.mark.parametrize("name", [
    "wheelchair", "Wheelchairs", "person in wheelchair", "people", "toilet", "toilet bowl", "car", "chair",
    "no_ramp", "door handle", "trampoline", "disabled",
])
def test_things_that_are_not_our_classes_are_dropped(name):
    assert yd.map_class(name) is None


def test_label_files_are_remapped_and_unmapped_boxes_dropped():
    mapping = yd.class_map(["person", "Stairs", "Ramp"])
    assert mapping == {1: yd.CLASSES.index("stairs"), 2: yd.CLASSES.index("ramp")}
    text, classes = yd.remap_label_text("0 0.5 0.5 0.2 0.2\n1 0.4 0.4 0.1 0.3\n2 0.5 0.6 0.3 0.2\n", mapping)
    assert classes == [1, 0]
    assert text == "1 0.400000 0.400000 0.100000 0.300000\n0 0.500000 0.600000 0.300000 0.200000\n"


def test_polygons_become_boxes_and_bad_rows_are_skipped():
    mapping = {0: 0}
    text, classes = yd.remap_label_text("0 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6\n0 1.5 0.5 0.2 0.2\nx y\n0 a b c d\n", mapping)
    assert classes == [0] and text == "0 0.300000 0.400000 0.400000 0.400000\n"


def test_empty_result_has_no_trailing_newline():
    assert yd.remap_label_text("0 0.5 0.5 0.2 0.2", {}) == ("", [])


def test_balancer_caps_classes_but_keeps_images_that_add_a_rare_one():
    b = yd.Balancer(cap_per_class=2, background_share=0.5)
    stairs, ramp = 1, 0
    assert [b.take([stairs]) for _ in range(3)] == [True, True, False]
    assert b.take([stairs, ramp])                     # brings a ramp: taken
    assert not b.take([stairs, stairs])


def test_background_images_are_a_limited_share():
    b = yd.Balancer(cap_per_class=100, background_share=0.25)
    for _ in range(8):
        b.take([1])
    took = [b.take([]) for _ in range(5)]
    assert sum(took) == 3                              # about 25% of everything taken (3 of 11)


def test_dataset_splits_and_yaml(tmp_path):
    for split in ("train", "valid"):
        (tmp_path / split / "images").mkdir(parents=True)
        (tmp_path / split / "labels").mkdir(parents=True)
        (tmp_path / split / "images" / "a.jpg").write_bytes(b"x")
        (tmp_path / split / "images" / "notes.txt").write_text("x")
    splits = yd.dataset_splits(tmp_path)
    assert set(splits) == {"train", "val"} and splits["val"][0][1].name == "a.txt"
    y = yd.data_yaml(tmp_path)
    assert "train: train/images" in y and "  0: ramp" in y and f"  {len(yd.CLASSES) - 1}: door" in y


def test_per_dataset_overrides_win_over_the_rules():
    names = ["Steps", "Handrail", "Ground"]
    assert yd.class_map(names) == {0: yd.CLASSES.index("stairs"), 1: yd.CLASSES.index("handrail")}
    assert yd.class_map(names, {"Steps": "escalator", "Handrail": None}) == {0: yd.CLASSES.index("escalator")}
