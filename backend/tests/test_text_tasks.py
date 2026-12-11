"""The text model's questions, decisions, keyword baseline and metrics (no torch needed)."""

import pytest

from app.ml import text_tasks as tt

NONE = {k: "not_stated" for k in tt.FEATURE_KEYS}


def row(text="Ramps at every entrance.", about=True, place="Amanora Mall", key="amanora", source="result page",
        **labels):
    return {"id": text[:8], "place_key": key, "place_name": place, "category": "mall", "source": source,
            "context": "", "text": text, "about": about, "labels": {**NONE, **labels}}


def test_a_sentence_about_the_place_asks_eleven_questions_with_nli_labels():
    pairs = tt.pairs_for_row(row(ramp="present", lift_or_elevator_sign="absent"))
    assert len(pairs) == 11 and pairs[0].task == "about" and pairs[0].nli_label == "entailment"
    by_task = {p.task: p for p in pairs}
    assert by_task["ramp"].nli_label == "entailment"
    assert by_task["lift_or_elevator_sign"].nli_label == "contradiction"
    assert by_task["handrail"].nli_label == "neutral"
    assert by_task["ramp"].hypothesis == "Amanora Mall has a ramp for wheelchair users."
    assert by_task["ramp"].premise == "Amanora Mall: Ramps at every entrance."


def test_a_sentence_about_another_place_only_teaches_about():
    pairs = tt.pairs_for_row(row(about=False))
    assert [(p.task, p.nli_label) for p in pairs] == [("about", "contradiction")]


def test_unlabelled_rows_still_get_all_questions():
    pairs = tt.pairs_for_row({"place_name": "X", "category": "", "text": "t", "source": "official website"},
                             with_labels=False)
    assert len(pairs) == 11 and pairs[0].premise == "The place's own website: t"
    assert pairs[0].hypothesis == "This text is about X, a place in Pune."


@pytest.mark.parametrize("probs, t, expected", [
    ({"entailment": 0.8, "neutral": 0.1, "contradiction": 0.1}, 0.5, "present"),
    ({"entailment": 0.1, "neutral": 0.1, "contradiction": 0.8}, 0.5, "absent"),
    ({"entailment": 0.45, "neutral": 0.1, "contradiction": 0.45}, 0.5, "not_stated"),   # not confident
    ({"entailment": 0.6, "neutral": 0.1, "contradiction": 0.3}, 0.7, "not_stated"),
    ({"entailment": 0.3, "neutral": 0.6, "contradiction": 0.1}, 0.2, "not_stated"),     # neutral wins
])
def test_feature_decisions(probs, t, expected):
    assert tt.decide_feature(probs, t) == expected


def test_features_are_dropped_when_the_sentence_is_not_about_the_place():
    yes = {"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05}
    feats = {k: yes for k in tt.FEATURE_KEYS}
    p = tt.decide({"entailment": 0.3}, feats, tt.Thresholds(about=0.5, feature=0.5))
    assert not p.about and set(p.labels.values()) == {"not_stated"} and p.raw_labels["ramp"] == "present"


@pytest.mark.parametrize("text, expected", [
    ("Amanora has ramps and lifts.", {"ramp": "present", "lift_or_elevator_sign": "present"}),
    ("Amanora has no lifts at all.", {"lift_or_elevator_sign": "absent"}),
    ("Amanora is not wheelchair accessible.", {"accessible_entrance": "absent"}),
    ("Wheelchair accessible toilets at Amanora.", {"accessible_entrance": "present", "accessible_toilet_sign": "present"}),
    ("Disabled parking near the Amanora gate.", {"accessible_parking_sign": "present"}),
])
def test_keyword_baseline(text, expected):
    p = tt.keyword_predict(row(text=text))
    assert p.about and {k: v for k, v in p.labels.items() if v != "not_stated"} == expected


def test_keyword_baseline_about_needs_the_name_or_the_official_site():
    assert not tt.keyword_predict(row(text="Best ramps in Hadapsar malls.")).about
    assert tt.keyword_predict(row(text="Ramps at every gate.", source="official website")).about
    assert tt.name_words("Amanora Mall, Pune") == {"amanora"}


def pred(about=True, **labels):
    lab = {**NONE, **labels}
    return tt.Prediction(about, 1.0 if about else 0.0, lab if about else dict(NONE), {}, lab)


def test_metrics_count_stated_labels_only():
    rows = [row(ramp="present"), row(lift_or_elevator_sign="absent"), row(about=False)]
    preds = [pred(ramp="present", handrail="present"),         # 1 TP, 1 FP
             pred(lift_or_elevator_sign="present"),            # wrong polarity: 1 FP + 1 FN
             pred(about=True, stairs="present")]               # about wrong; e2e FP
    s = tt.evaluate(rows, preds)
    assert s["about"]["accuracy"] == round(2 / 3, 3)
    g = s["features_given_about"]["micro"]
    assert (g["precision"], g["recall"]) == (round(1 / 3, 3), 0.5)       # tp 1, fp 2, fn 1
    e = s["end_to_end"]["micro"]
    assert e["precision"] == 0.25 and e["recall"] == 0.5                  # one more fp from the wrong-about row
    assert s["features_given_about"]["per_feature"]["ramp"]["present"]["f1"] == 1.0
    assert s["features_given_about"]["per_feature"]["lift_or_elevator_sign"]["absent"]["support"] == 1


def test_perfect_predictions_score_one():
    rows = [row(ramp="present"), row(about=False)]
    s = tt.evaluate(rows, [pred(ramp="present"), pred(about=False)])
    assert s["end_to_end"]["micro"]["f1"] == 1.0 and s["about"]["about_no"]["f1"] == 1.0


def test_folds_hold_out_whole_places_and_spread_off_topic_rows():
    rows = [row(text=f"s{i}", key=f"p{i % 8}", about=i % 8 not in (0, 1)) for i in range(40)]
    folds = tt.place_folds(rows, k=2)
    assert sum(len(f) for f in folds) == 40
    keys = [{r["place_key"] for r in f} for f in folds]
    assert keys[0].isdisjoint(keys[1])
    assert all(any(not r["about"] for r in f) for f in folds)        # p0 and p1 in different folds
    assert tt.place_folds(rows, k=2) == folds                         # deterministic


def test_place_swap_pairs_teach_that_the_name_matters():
    rows = [
        row("Ramps at Amanora Mall entrances.", place="Amanora Mall", key="amanora"),
        row("Lifts to every floor.", place="Seasons Mall", key="seasons"),             # does not name its place
        row("Seasons Mall has wide corridors.", about=False, place="Seasons Mall", key="seasons"),  # not about it
        row("Phoenix Marketcity has ramps.", place="Phoenix Marketcity", key="phoenix"),
        row("Nice food.", place="Cafe Good Luck", key="goodluck") | {"category": "restaurant"},
    ]
    swaps = tt.swapped_about_pairs(rows, per_sentence=5)
    asked = {(p.row_id.split("~")[0], p.hypothesis) for p in swaps}
    assert all(p.task == "about" and p.nli_label == "contradiction" for p in swaps)
    # only sentences that are about their place and name it; only other places of the same kind
    assert asked == {
        ("Ramps at", "This text is about Seasons Mall, a mall in Pune."),
        ("Ramps at", "This text is about Phoenix Marketcity, a mall in Pune."),
        ("Phoenix ", "This text is about Amanora Mall, a mall in Pune."),
        ("Phoenix ", "This text is about Seasons Mall, a mall in Pune."),
    }
    assert swaps[0].premise == "A web page: Ramps at Amanora Mall entrances."
    assert len(tt.swapped_about_pairs(rows, per_sentence=1)) == 2


def test_a_place_named_in_the_sentence_is_never_the_swap():
    rows = [row("Ruby Hall Clinic, near Jehangir Hospital, has ramps.", place="Ruby Hall Clinic", key="ruby"),
            row("x", place="Jehangir Hospital", key="jehangir"), row("y", place="Deenanath Hospital", key="dmh")]
    hyps = {p.hypothesis for p in tt.swapped_about_pairs(rows, per_sentence=5)}
    assert hyps == {"This text is about Deenanath Hospital, a mall in Pune."}


def test_training_pairs_add_swaps_only_when_asked():
    rows = [row("Ramps at Amanora Mall.", place="Amanora Mall", key="a"), row("Phoenix Marketcity ramps.",
                                                                               place="Phoenix Marketcity", key="p")]
    assert len(tt.training_pairs(rows)) == 22
    assert len(tt.training_pairs(rows, swaps=2)) == 24


def test_the_epoch_is_chosen_from_a_stable_region_not_a_spike():
    dec11 = [0.685, 0.746, 0.697, 0.735, 0.737, 0.743]
    history = [{"epoch": e, "validation_f1": f} for e, f in enumerate(dec11, start=1)]
    assert tt.choose_epoch(history)["epoch"] == 6                    # not the 2-epoch spike
    round3 = [0.70, 0.70, 0.69, 0.71, 0.73, 0.73]
    assert tt.choose_epoch([{"epoch": e, "validation_f1": f} for e, f in enumerate(round3, 1)])["epoch"] == 6
    assert tt.choose_epoch([{"epoch": 1, "validation_f1": 0.5}])["epoch"] == 1
