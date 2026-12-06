"""Image Analysis agent with the network and Gemini replaced by fakes."""

import math

import pytest
import requests

from app.agents import image_analysis as ia
from app.agents.contracts import ACCESSIBILITY_FEATURE_CLASSES, FeatureFinding, ImageAnalysisInput, ImageAnalysisOutput
from app.llm_client import LLMError

JPEG = b"\xff\xd8\xff\xe0" + b"j" * 20
PNG = b"\x89PNG\r\n\x1a\n" + b"p" * 20
WEBP = b"RIFF\x00\x00\x00\x00WEBP" + b"w" * 20
COMMONS = "https://upload.wikimedia.org/wikipedia/commons/a/ab/Shaniwar_Wada.jpg"
THUMB = "https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/Shaniwar_Wada.jpg/960px-Shaniwar_Wada.jpg"


def http_error(code):
    response = requests.Response()
    response.status_code = code
    return requests.HTTPError(f"{code} error", response=response)


@pytest.fixture(autouse=True)
def no_throttle(monkeypatch):
    monkeypatch.setattr(ia.wikimedia_throttle, "wait", lambda: None)


class Fakes:
    def __init__(self, monkeypatch):
        self.files: dict[str, bytes | Exception] = {}
        self.fetched: list[str] = []
        self.answer = {"photos": [], "findings": []}
        self.calls: list[tuple[str, list]] = []
        monkeypatch.setattr(ia, "_fetch", self._fetch)
        monkeypatch.setattr(ia, "generate_json", self._generate)

    def _fetch(self, url):
        self.fetched.append(url)
        outcome = self.files.get(url, http_error(404))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def _generate(self, prompt, images=None, retries=3):
        self.calls.append((prompt, images))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def fakes(monkeypatch):
    return Fakes(monkeypatch)


def run(urls, name="Shaniwar Wada"):
    return ia.analyze_images(ImageAnalysisInput(location_id="loc_1", location_name=name, image_urls=urls))


def photos(*shows):
    return [{"photo": k, "shows_place": s, "description": f"view {k}"} for k, s in enumerate(shows, 1)]


def finding(feature, photo, status="present", confidence=0.9, what="seen"):
    return {"feature": feature, "photo": photo, "status": status, "confidence": confidence, "what": what}


# ── downloading ─────────────────────────────────────────────────────────

def test_tracking_parameters_are_dropped_before_the_thumbnail_rewrite():
    # what the Commons API really returns since 2025
    tracked = COMMONS + "?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=original"
    assert ia.canonical_url(tracked) == COMMONS
    assert ia.thumbnail_url(tracked) == THUMB
    assert ia.canonical_url("https://x/a.jpg#frag") == "https://x/a.jpg"


def test_tracked_urls_are_downloaded_as_thumbnails_and_reported_clean(fakes):
    fakes.files[THUMB] = JPEG
    fakes.answer = {"photos": photos(True), "findings": [finding("stairs", 1)]}
    out = run([COMMONS + "?utm_source=x", COMMONS])                 # same file twice
    assert fakes.fetched == [THUMB] and out.processed_image_count == 1
    assert out.features["stairs"].source_images == [COMMONS]


def test_commons_originals_become_thumbnails_and_other_urls_are_kept():
    assert ia.thumbnail_url(COMMONS) == THUMB
    assert ia.thumbnail_url("https://example.org/a/ab/x.jpg") == "https://example.org/a/ab/x.jpg"
    assert ia.thumbnail_url(THUMB) == THUMB   # already a thumbnail: not nested again


def test_mime_is_sniffed_from_the_bytes():
    assert ia.sniff_mime(JPEG) == "image/jpeg"
    assert ia.sniff_mime(PNG) == "image/png"
    assert ia.sniff_mime(WEBP) == "image/webp"
    assert ia.sniff_mime(b"GIF89a....") is None
    assert ia.sniff_mime(b"<html>error</html>") is None
    assert ia.sniff_mime(b"RIFF\x00\x00\x00\x00WAVE") is None


def test_thumbnail_is_tried_first(fakes):
    fakes.files[THUMB] = JPEG
    assert ia.download_image(COMMONS) == (JPEG, "image/jpeg")
    assert fakes.fetched == [THUMB]


def test_original_is_used_when_the_thumbnail_fails(fakes):
    fakes.files[COMMONS] = PNG
    assert ia.download_image(COMMONS) == (PNG, "image/png")
    assert fakes.fetched == [THUMB, COMMONS]


def test_every_attempt_is_named_in_the_error(fakes):
    fakes.files[THUMB] = http_error(429)
    fakes.files[COMMONS] = http_error(403)
    with pytest.raises(ValueError, match="^thumbnail: HTTP 429; original: HTTP 403$"):
        ia.download_image(COMMONS)


def test_network_errors_are_named_too(fakes):
    fakes.files[THUMB] = requests.ConnectionError("reset")
    fakes.files[COMMONS] = ValueError("larger than 5 MB")
    with pytest.raises(ValueError, match="thumbnail: ConnectionError: reset; original: ValueError: larger than 5 MB"):
        ia.download_image(COMMONS)


def test_non_image_content_is_refused_with_a_reason(fakes):
    fakes.files[THUMB] = b"<html>rate limited</html>"
    fakes.files[COMMONS] = b"<html>rate limited</html>"
    with pytest.raises(ValueError, match="not a JPEG/PNG/WebP"):
        ia.download_image(COMMONS)


def test_other_hosts_are_fetched_once(fakes):
    with pytest.raises(ValueError, match="^thumbnail: HTTP 404$"):
        ia.download_image("https://example.org/x.jpg")
    assert fakes.fetched == ["https://example.org/x.jpg"]


class FakeResponse:
    def __init__(self, chunks, status_code=200, headers=None):
        self.chunks = chunks
        self.status_code = status_code
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, size):
        yield from self.chunks


def test_fetch_sends_our_user_agent_and_caps_the_size(monkeypatch):
    seen = {}

    def fake_get(url, headers, timeout, stream):
        seen.update(headers=headers, stream=stream)
        return FakeResponse([b"a" * 600_000] * 10)   # 6 MB

    monkeypatch.setattr(ia.requests, "get", fake_get)
    with pytest.raises(ValueError, match="larger than"):
        ia._fetch("https://x/y.jpg")
    assert seen["headers"]["User-Agent"] == ia.USER_AGENT and seen["stream"] is True

    monkeypatch.setattr(ia.requests, "get", lambda *a, **k: FakeResponse([b"ab", b"cd"]))
    assert ia._fetch("https://x/y.jpg") == b"abcd"


def test_rate_limit_is_retried_once_after_the_requested_wait(monkeypatch):
    responses = [FakeResponse([], 429, {"Retry-After": "4"}), FakeResponse([b"ok"])]
    waits = []
    monkeypatch.setattr(ia.requests, "get", lambda *a, **k: responses.pop(0))
    monkeypatch.setattr(ia.time, "sleep", waits.append)
    assert ia._fetch("https://x/y.jpg") == b"ok" and waits == [4.0]


def test_a_second_rate_limit_gives_up(monkeypatch):
    class Limited(FakeResponse):
        def raise_for_status(self):
            raise ia.requests.HTTPError("429 Too Many Requests")
    responses = [FakeResponse([], 429, {"Retry-After": "999"}), Limited([], 429)]
    waits = []
    monkeypatch.setattr(ia.requests, "get", lambda *a, **k: responses.pop(0))
    monkeypatch.setattr(ia.time, "sleep", waits.append)
    with pytest.raises(ia.requests.HTTPError):
        ia._fetch("https://x/y.jpg")
    assert waits == [ia.MAX_RETRY_AFTER]                      # long waits are capped


@pytest.mark.parametrize("value, expected", [("4", 4.0), (None, 3.0), ("soon", 3.0), ("0", 1.0), ("120", 10.0)])
def test_retry_after_parsing(value, expected):
    assert ia._retry_after(value) == expected


# ── the agent ───────────────────────────────────────────────────────────

def test_no_urls_means_nothing_verified_and_no_model_call(fakes):
    out = run([])
    assert out.processed_image_count == 0 and fakes.calls == []
    assert set(out.features) == set(ACCESSIBILITY_FEATURE_CLASSES)
    assert all(f.detected is None for f in out.features.values())


def test_every_download_failing_is_an_error_not_an_empty_result(fakes):
    with pytest.raises(ia.ImageAnalysisError, match="none of the 2 photos"):
        run(["https://x/1.jpg", "https://x/2.jpg"])
    assert fakes.calls == []


def test_failed_downloads_are_skipped_and_photo_numbers_follow_the_sent_photos(fakes):
    fakes.files["https://x/2.jpg"] = JPEG
    fakes.files["https://x/3.jpg"] = PNG
    fakes.answer = {"photos": photos(True, True), "findings": [finding("ramp", 2)]}
    out = run(["https://x/1.jpg", "https://x/2.jpg", "https://x/3.jpg"])
    assert out.processed_image_count == 2
    assert fakes.calls[0][1] == [(JPEG, "image/jpeg"), (PNG, "image/png")]
    assert out.features["ramp"].source_images == ["https://x/3.jpg"]   # photo 2 = third URL
    assert any("skipped" in n and "https://x/1.jpg" in n for n in out.notes)


def test_at_most_max_images_are_sent_and_duplicates_once(fakes):
    urls = [f"https://x/{i}.jpg" for i in range(7)]
    for u in urls:
        fakes.files[u] = JPEG
    fakes.answer = {"photos": photos(*[True] * ia.MAX_IMAGES), "findings": []}
    out = run([urls[0], urls[0]] + urls[1:])
    assert len(fakes.calls[0][1]) == ia.MAX_IMAGES == out.processed_image_count
    assert fakes.fetched == urls[:ia.MAX_IMAGES]


def test_model_failure_is_an_error(fakes):
    fakes.files["https://x/1.jpg"] = JPEG
    fakes.answer = LLMError("quota")
    with pytest.raises(ia.ImageAnalysisError, match="vision model failed"):
        run(["https://x/1.jpg"])


@pytest.mark.parametrize("answer", [[], "nope", {"findings": []}, {"photos": "x"}])
def test_garbage_answers_are_errors(fakes, answer):
    fakes.files["https://x/1.jpg"] = JPEG
    fakes.answer = answer
    with pytest.raises(ia.ImageAnalysisError):
        run(["https://x/1.jpg"])


def test_prompt_names_the_place_the_photo_count_and_every_feature(fakes):
    fakes.files["https://x/1.jpg"] = JPEG
    run(["https://x/1.jpg"], name="Aga Khan Palace")
    prompt = fakes.calls[0][0]
    assert "Aga Khan Palace" in prompt and "PHOTOS: 1" in prompt
    for key in ACCESSIBILITY_FEATURE_CLASSES:
        assert f"- {key}:" in prompt


# ── parsing / validating the answer ─────────────────────────────────────

URLS = ["u1", "u2", "u3"]


def parse(photo_list, findings):
    return ia.parse_answer({"photos": photo_list, "findings": findings}, URLS)


def test_a_clear_finding_is_reported_with_its_photo_and_description():
    features, notes = parse(photos(True), [finding("ramp", 1, what="ramp beside entrance steps")])
    ramp = features["ramp"]
    assert (ramp.detected, ramp.confidence, ramp.source_images, ramp.detection_method) == (True, 0.9, ["u1"], "vlm")
    assert ramp.descriptions == ["Photo 1: ramp beside entrance steps"]
    assert all(features[k].detected is None for k in ACCESSIBILITY_FEATURE_CLASSES if k != "ramp")
    assert set(features) == set(ACCESSIBILITY_FEATURE_CLASSES)


def test_findings_from_photos_that_do_not_show_the_place_are_dropped():
    features, notes = parse(photos(False, True), [finding("ramp", 1), finding("stairs", 2)])
    assert features["ramp"].detected is None and features["stairs"].detected is True
    assert any(n.startswith("Photo 1 REJECTED") for n in notes)


def test_photos_without_a_verdict_are_rejected():
    features, notes = parse(photos(True), [finding("ramp", 2)])
    assert features["ramp"].detected is None
    assert any(n.startswith("Photo 2 REJECTED (the model gave no verdict)") for n in notes)
    assert any(n.startswith("Photo 3 REJECTED") for n in notes)


def test_only_the_first_verdict_for_a_photo_counts():
    features, _ = parse(photos(False) + [{"photo": 1, "shows_place": True}], [finding("ramp", 1)])
    assert features["ramp"].detected is None


def test_shows_place_must_be_literally_true():
    features, _ = parse([{"photo": 1, "shows_place": "yes"}], [finding("ramp", 1)])
    assert features["ramp"].detected is None


@pytest.mark.parametrize("bad", [
    finding("escalator", 1),                     # unknown feature
    finding("ramp", 1, status="maybe"),          # unknown status
    finding("ramp", 0), finding("ramp", 4),      # photo out of range
    finding("ramp", True), finding("ramp", 1.5), finding("ramp", "1"),
    finding("ramp", 1, confidence=0.29),         # below the minimum
    finding("ramp", 1, confidence=1.5), finding("ramp", 1, confidence=-0.1),
    finding("ramp", 1, confidence=math.nan), finding("ramp", 1, confidence=None),
    finding("ramp", 1, confidence=True), finding("ramp", 1, confidence="high"),
    "ramp",
])
def test_invalid_findings_are_dropped(bad):
    features, _ = parse(photos(True, True, True), [bad])
    assert all(f.detected is None for f in features.values())


def test_numeric_strings_and_whole_floats_are_accepted():
    features, _ = parse(photos(True, True), [finding("ramp", 2.0, confidence="0.8")])
    assert features["ramp"].detected is True and features["ramp"].confidence == 0.8
    assert features["ramp"].source_images == ["u2"]


def test_minimum_confidence_is_inclusive():
    features, _ = parse(photos(True), [finding("ramp", 1, confidence=0.3)])
    assert features["ramp"].confidence == 0.3


def test_absent_is_capped_because_one_photo_never_shows_everything():
    features, _ = parse(photos(True), [finding("accessible_entrance", 1, status="absent", confidence=0.95)])
    entrance = features["accessible_entrance"]
    assert entrance.detected is False and entrance.confidence == ia.ABSENT_MAX_CONFIDENCE


def test_absent_below_the_cap_keeps_its_confidence():
    features, _ = parse(photos(True), [finding("ramp", 1, status="absent", confidence=0.4)])
    assert features["ramp"].confidence == 0.4


def test_seeing_a_feature_beats_not_seeing_it_elsewhere():
    features, _ = parse(photos(True, True), [
        finding("accessible_entrance", 1, status="absent", confidence=0.6),
        finding("accessible_entrance", 2, status="present", confidence=0.6),
    ])
    entrance = features["accessible_entrance"]
    assert entrance.detected is True and entrance.source_images == ["u2"]


def test_several_photos_give_the_best_confidence_and_strongest_photo_first():
    features, _ = parse(photos(True, True, True), [
        finding("stairs", 1, confidence=0.6, what="a"),
        finding("stairs", 3, confidence=0.9, what="b"),
        finding("stairs", 1, confidence=0.5, what="c"),
    ])
    stairs = features["stairs"]
    assert stairs.confidence == 0.9 and stairs.source_images == ["u3", "u1"]
    assert stairs.descriptions == ["Photo 3: b", "Photo 1: a", "Photo 1: c"]


def test_missing_findings_list_means_nothing_seen():
    features, notes = ia.parse_answer({"photos": photos(True)}, ["u1"])
    assert all(f.detected is None for f in features.values()) and len(notes) == 1


# ── how the orchestrator turns this into evidence ──────────────────────

def test_findings_become_scored_observations_with_what_was_seen():
    from app.services.assessment import image_observations
    features, _ = parse(photos(True, True), [
        finding("ramp", 1, what="steel ramp at gate"),
        finding("accessible_entrance", 2, status="absent", confidence=0.9),
    ])
    out = ImageAnalysisOutput(location_id="loc_1", features=features, processed_image_count=2)
    obs = {o.feature: o for o in image_observations(out)}
    assert set(obs) == {"ramp", "accessible_entrance"}
    assert obs["ramp"].status == "detected" and obs["ramp"].evidence == "vlm: Photo 1: steel ramp at gate (u1)"
    assert obs["accessible_entrance"].status == "not_detected" and obs["accessible_entrance"].confidence == 0.6


def test_findings_without_descriptions_keep_the_old_evidence_format():
    from app.services.assessment import image_observations
    out = ImageAnalysisOutput(location_id="l", processed_image_count=1, features={
        "ramp": FeatureFinding(detected=True, confidence=0.7, source_images=["a", "b", "c"], detection_method="yolo")})
    assert image_observations(out)[0].evidence == "yolo: a, b"
