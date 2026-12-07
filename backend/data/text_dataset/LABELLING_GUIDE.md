# Labelling guide (text model, Step 2)

Open `label_sheet_test.csv` in Excel. One row = one sentence found about one of
the 20 benchmark places. The columns ABOUT and ENTRANCE ... SEATING are
pre-filled by a model: **check every row and fix what is wrong**; fill rows
the model left empty. Save as CSV (same file name, same columns).

These hand-checked rows are the gold test set: the text model is scored on
them and never trains on them. `label_sheet_train.csv` (other places) is
used as pre-labelled; fixing rows there is optional and only helps.

## ABOUT: Y or N
Y only if the sentence says something about THIS place (column `place`).
- N: another place ("Vaishali Lodge, Katraj" for Vaishali restaurant on FC Road).
- N: lists or directories of other places ("Best wheelchair accessible restaurants in Kalyani Nagar ...").
- N: generic text (policies, a disability-certificate camp, Pune Metro facilities, hotels "near" the place).
- Y: a review, guide, listing or the place's own site describing the place.

## Feature columns: P, A or empty
Only when ABOUT = Y (otherwise leave them all empty).
- P = the sentence says the place HAS it ("lifts to all floors" -> LIFT = P).
- A = the sentence says it is MISSING or unusable ("no lifts", "not wheelchair accessible" -> ENTRANCE = A).
- empty = the sentence says nothing about it. Never guess from silence.

| Column | Meaning |
|---|---|
| ENTRANCE | step-free way in for a wheelchair (level, ramped or lift entrance); "wheelchair accessible" about the place counts |
| STAIRS | steps/stairs on the way in or between main areas (P = there ARE stairs, which is a barrier) |
| RAMP | a ramp usable by wheelchair users |
| LIFT | a passenger lift / elevator (escalators do not count) |
| HANDRAIL | handrails or grab bars |
| TOILET | an accessible / wheelchair / "handicapped" restroom |
| PARKING | accessible / reserved disabled parking or a drop-off point |
| OBSTRUCTION | something blocking the path (P = there IS an obstruction, a barrier) |
| INSIDE | moving around inside is possible / easy for wheelchair users (wide corridors, ground floor accessible) |
| SEATING | accessible seating or service counters |

## Examples
| place | sentence | ABOUT | labels |
|---|---|---|---|
| Amanora Mall | Special restrooms for the handicapped: Available at West Block & East Block. | Y | TOILET=P |
| Fergusson College | A ramp ... allows students on wheelchairs to access the building. However, once inside, there are no lifts | Y | RAMP=P, LIFT=A |
| Lal Mahal | Unfortunately, Lal Mahal is not wheelchair accessible due to ... steps | Y | ENTRANCE=A, STAIRS=P |
| Aga Khan Palace | The ground floor and gardens are wheelchair accessible. | Y | ENTRANCE=P, INSIDE=P |
| Vaishali | VAISHALI LODGE - Pune Saswad Rd Katraj ... No elevators. | N | (all empty) |
| Amanora Mall | Best Wheelchair Accessible restaurants in Amanora Mall ... Book through EazyDiner | N | (all empty) |

Tip: sort or filter by `place` to work place by place; most rows need only a glance.
