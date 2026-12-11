"""The owner's "what to fix" plan and the photo check."""

import base64
import io

import pytest

from app.agents.contracts import Detection, OSMTag
from app.services import assessment as svc
from app.services.fixes import ACTIONS, improvement_plan
from tests.test_orchestrator import BAD, agents, loc  # noqa: F401  (fixture)

QUOTE = {"clause": "4.1", "quote": "Ramps shall have a gradient of 1:12.", "source": "Harmonised Guidelines 2021"}


def report(agents, text=BAD):
    agents["text"] = text
    return svc.run_pipeline(loc(), [OSMTag(key="wheelchair", value="no")], [], ["s"])


def test_barriers_and_missing_features_come_first_with_their_score_gain(agents):
    r = report(agents)
    plan = improvement_plan(r, requirement=lambda f, c: QUOTE)
    problems = [(f.feature, f.problem) for f in plan.fixes]
    assert problems[:3] and {p for _, p in problems[:3]} <= {"barrier", "missing"}
    assert ("stairs", "barrier") in problems and ("lift_or_elevator_sign", "missing") in problems
    order = {"barrier": 0, "missing": 0, "unclear": 1, "unknown": 2}
    ranks = [(order[f.problem], -f.gain) for f in plan.fixes]
    assert ranks == sorted(ranks)                                      # worst problems, biggest gains first
    entrance = next(f for f in plan.fixes if f.feature == "accessible_entrance")
    assert entrance.gain > 0 and entrance.action == ACTIONS["accessible_entrance"]
    assert entrance.requirement == QUOTE
    assert plan.current_score == pytest.approx(r.scoring.overall_score, abs=0.1)
    assert plan.potential_score > plan.current_score + max(f.gain for f in plan.fixes) - 0.1
    assert not any(f.feature == "ramp" and f.problem in ("barrier", "missing") for f in plan.fixes)


def test_gains_follow_the_profile_and_a_failing_quote_is_left_out(agents):
    r = report(agents)

    def broken(feature, category):
        raise RuntimeError("no corpus")
    wheel = {f.feature: f.gain for f in improvement_plan(r, requirement=broken).fixes}
    stroller = improvement_plan(r, "stroller", requirement=broken)
    assert stroller.profile_label == "Parent with a stroller"
    assert {f.feature: f.gain for f in stroller.fixes}["accessible_seating"] == 0.0    # seating does not count
    assert wheel["accessible_seating"] > 0
    assert all(f.requirement is None for f in stroller.fixes)
    with pytest.raises(ValueError):
        improvement_plan(r, "skateboard")


def test_fixes_endpoint(client, db, agents, monkeypatch):
    from tests.test_recommendation import assess, place
    target = place(db, "Fix Place")
    assess(db, target, 50)
    r = report(agents)
    row = svc.latest_assessment(db, target.id)
    row.report = r.model_dump(mode="json")
    db.flush()
    monkeypatch.setattr("app.agents.rag_verification.requirement", lambda f, c="": QUOTE)
    body = client.get(f"/locations/{target.id}/fixes", params={"profile": "walker"}).json()
    assert body["profile"] == "walker" and body["fixes"][0]["requirement"] == QUOTE
    assert client.get(f"/locations/{target.id}/fixes", params={"profile": "x"}).status_code == 422
    assert client.get("/locations/loc_nope/fixes").status_code == 404


# ── photo check ──────────────────────────────────────────────────────────
def jpeg(size=(400, 300)) -> bytes:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    for x in range(0, size[0], 20):                      # stripes: sharp enough for the blur check
        d.line([(x, 0), (x, size[1])], fill="black", width=3)
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


class RampDetector:
    def detect(self, images):
        return [[Detection(label="ramp", confidence=0.88, box=[0.1, 0.5, 0.6, 0.95]),
                 Detection(label="door", confidence=0.7, box=[0.4, 0.1, 0.6, 0.6])] for _ in images]


def test_a_photo_of_a_ramped_entrance(client, db, monkeypatch):
    from app.agents import image_analysis
    monkeypatch.setattr(image_analysis, "_detector", RampDetector())
    monkeypatch.setattr("app.agents.rag_verification.requirement", lambda f, c="": QUOTE)
    body = client.post("/photo-check", json={"image_base64": base64.b64encode(jpeg()).decode()}).json()
    assert body["kept"] and body["scene"] == "exterior" and len(body["detections"]) == 2
    found = {f["feature"]: f for f in body["findings"]}
    assert found["ramp"]["detected"] and found["ramp"]["confidence"] == 0.88
    assert found["accessible_entrance"]["what"] == "entrance with a ramp"
    assert found["ramp"]["requirement"] == QUOTE and body["added_to"] is None


def test_a_photo_can_become_evidence_for_a_place(client, db, monkeypatch, agents):
    from app.agents import image_analysis
    from tests.test_recommendation import assess, place
    monkeypatch.setattr(image_analysis, "_detector", RampDetector())
    target = place(db, "Photo Place")
    assess(db, target, 50)
    row = svc.latest_assessment(db, target.id)
    row.report = report(agents).model_dump(mode="json")
    db.flush()
    body = client.post("/photo-check", json={"image_base64": base64.b64encode(jpeg()).decode(),
                                             "location_id": target.id, "add_as_evidence": True}).json()
    assert body["added_to"] == "Photo Place"
    user = [o for o in body["assessment"]["observations"] if o["source"] == "user"]
    assert {o["feature"] for o in user} >= {"ramp", "accessible_entrance"}
    assert any("visitor photo: entrance with a ramp" in o["evidence"] for o in user)


def test_bad_uploads_are_refused_politely(client, db):
    assert client.post("/photo-check", json={"image_base64": "not base64!!"}).status_code == 422
    tiny = io.BytesIO()
    from PIL import Image
    Image.new("RGB", (50, 50)).save(tiny, "PNG")
    body = client.post("/photo-check", json={"image_base64": base64.b64encode(tiny.getvalue()).decode()}).json()
    assert body["kept"] is False and body["reason"].startswith("too small")
