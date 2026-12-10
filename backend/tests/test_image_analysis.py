"""Image Analysis agent: downloads, pixel checks, scenes and detections, with
the network and both models (CLIP, YOLO) replaced by fakes."""

import io
import random

import pytest
import requests

from app.agents import image_analysis as ia
from app.agents.contracts import (ACCESSIBILITY_FEATURE_CLASSES, Detection, FeatureFinding, ImageAnalysisInput,
                                  ImageAnalysisOutput)

JPEG = b"\xff\xd8\xff\xe0" + b"j" * 20
PNG = b"\x89PNG\r\n\x1a\n" + b"p" * 20
WEBP = b"RIFF\x00\x00\x00\x00WEBP" + b"w" * 20
COMMONS = "https://upload.wikimedia.org/wikipedia/commons/a/ab/Shaniwar_Wada.jpg"
THUMB = "https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/Shaniwar_Wada.jpg/960px-Shaniwar_Wada.jpg"


def http_error(code):
    response = requests.Response()
    response.status_code = code
    return requests.HTTPError(f"{code} error", response=response)


def photo(seed=0, size=(320, 240), flat=False):
    """A real JPEG: random noise (sharp, distinct per seed) or one flat colour (blurry)."""
    from PIL import Image
    rng = random.Random(seed)
    if flat:
        img = Image.new("RGB", size, (120, 120, 120))
    else:
        img = Image.frombytes("RGB", size, bytes(rng.randrange(256) for _ in range(size[0] * size[1] * 3)))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def no_throttle(monkeypatch):
    monkeypatch.setattr(ia.wikimedia_throttle, "wait", lambda: None)


class FakeDetector:
    def __init__(self, boxes=None, error=None):
        self.boxes = boxes or {}            # photo index (0-based, among analysed photos) -> [Detection]
        self.error = error
        self.seen = 0

    def detect(self, images):
        if self.error:
            raise self.error
        self.seen += len(images)
        return [self.boxes.get(i, []) for i in range(len(images))]


class FakeScenes:
    def __init__(self, answers=None):
        self.answers = answers or {}        # photo index (0-based, among sharp photos) -> (scene, relevance, other)

    def classify(self, images):
        return [self.answers.get(i, ("exterior", 0.9, "a portrait")) for i in range(len(images))]


def det(label, confidence=0.8):
    return Detection(label=label, confidence=confidence, box=[0.1, 0.1, 0.5, 0.5])


class Fakes:
    def __init__(self, monkeypatch):
        self.files: dict[str, bytes | Exception] = {}
        self.fetched: list[str] = []
        self.detector = FakeDetector()
        self.scenes = FakeScenes()
        monkeypatch.setattr(ia, "_fetch", self._fetch)

    def _fetch(self, url):
        self.fetched.append(url)
        outcome = self.files.get(url, http_error(404))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def fakes(monkeypatch):
    return Fakes(monkeypatch)


def run(fakes, urls, name="Shaniwar Wada"):
    return ia.analyze_images(ImageAnalysisInput(location_id="loc_1", location_name=name, image_urls=urls),
                             detector=fakes.detector, scene_model=fakes.scenes)


def serve(fakes, n, start=0):
    urls = [f"https://x/{i}.jpg" for i in range(start, start + n)]
    for i, u in enumerate(urls, start=start):
        fakes.files[u] = photo(i)
    return urls


# ── downloading ─────────────────────────────────────────────────────────

def test_tracking_parameters_are_dropped_before_the_thumbnail_rewrite():
    # what the Commons API really returns since 2025
    tracked = COMMONS + "?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=original"
    assert ia.canonical_url(tracked) == COMMONS
    assert ia.thumbnail_url(tracked) == THUMB
    assert ia.canonical_url("https://x/a.jpg#frag") == "https://x/a.jpg"
    assert ia.canonical_url("https://cdn.example/img?id=5&w=800#f") == "https://cdn.example/img?id=5&w=800"


def test_tracked_urls_are_downloaded_as_thumbnails_and_reported_clean(fakes):
    fakes.files[THUMB] = photo(7)
    fakes.detector.boxes = {0: [det("stairs")]}
    out = run(fakes, [COMMONS + "?utm_source=x", COMMONS])          # same file twice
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
    out = run(fakes, [])
    assert out.processed_image_count == 0 and fakes.detector.seen == 0
    assert set(out.features) == set(ACCESSIBILITY_FEATURE_CLASSES)
    assert all(f.detected is None for f in out.features.values())


def test_every_download_failing_is_an_error_not_an_empty_result(fakes):
    with pytest.raises(ia.ImageAnalysisError, match="none of the 2 photos"):
        run(fakes, ["https://x/1.jpg", "https://x/2.jpg"])
    assert fakes.detector.seen == 0


def test_a_missing_photo_model_is_an_error_that_says_how_to_train_it(fakes, monkeypatch, tmp_path):
    serve(fakes, 1)
    monkeypatch.setattr(ia, "_detector", None)
    monkeypatch.setattr(ia, "YOLO_WEIGHTS", tmp_path / "accessibility.pt")
    monkeypatch.setattr(ia.Detector.__init__, "__defaults__", (tmp_path / "accessibility.pt",))
    with pytest.raises(ia.ImageAnalysisError, match="train_yolo.py"):
        ia.analyze_images(ImageAnalysisInput(location_id="l", location_name="P", image_urls=["https://x/0.jpg"]),
                          scene_model=fakes.scenes)


def test_detections_become_features_with_their_photo(fakes):
    urls = serve(fakes, 2)
    fakes.detector.boxes = {1: [det("ramp", 0.9), det("handrail", 0.6)]}
    out = run(fakes, urls)
    assert out.processed_image_count == 2
    ramp = out.features["ramp"]
    assert ramp.detected and ramp.confidence == 0.9 and ramp.source_images == [urls[1]]
    assert ramp.detection_method == "yolo" and ramp.descriptions == ["Photo 2: ramp (90%)"]
    assert out.features["handrail"].detected and out.features["stairs"].detected is None
    assert [p.detections for p in out.photos if p.kept][1][0].label == "ramp"


def test_small_blurry_and_duplicate_photos_are_rejected_with_reasons(fakes):
    fakes.files["https://x/small.jpg"] = photo(1, size=(120, 90))
    fakes.files["https://x/blur.jpg"] = photo(2, flat=True)
    fakes.files["https://x/a.jpg"] = photo(3)
    fakes.files["https://x/a-copy.jpg"] = photo(3)
    out = run(fakes, ["https://x/small.jpg", "https://x/blur.jpg", "https://x/a.jpg", "https://x/a-copy.jpg"])
    reasons = {p.url.rsplit("/", 1)[-1]: p.reason for p in out.photos if not p.kept}
    assert reasons["small.jpg"].startswith("too small") and reasons["blur.jpg"].startswith("too blurry")
    assert reasons["a-copy.jpg"] == "a near-duplicate of another photo"
    assert out.processed_image_count == 1 and fakes.detector.seen == 1


def test_photos_that_are_not_of_a_building_are_rejected_before_detection(fakes):
    urls = serve(fakes, 2)
    fakes.scenes.answers = {0: ("interior", 0.2, "food")}
    fakes.detector.boxes = {0: [det("stairs")]}                # index among the photos sent to YOLO
    out = run(fakes, urls)
    rejected = [p for p in out.photos if not p.kept]
    assert len(rejected) == 1 and rejected[0].url == urls[0] and rejected[0].reason == "looks like food, not the building"
    assert fakes.detector.seen == 1 and out.features["stairs"].source_images == [urls[1]]


def test_at_most_max_images_are_analysed_and_duplicate_urls_once(fakes, monkeypatch):
    monkeypatch.setattr(ia, "MAX_IMAGES", 3)
    urls = serve(fakes, 5)
    out = run(fakes, [urls[0], urls[0]] + urls[1:])
    assert out.processed_image_count == 3 and fakes.fetched == urls[:3]


def test_failed_downloads_are_noted_and_the_rest_analysed(fakes):
    urls = serve(fakes, 1, start=5)
    out = run(fakes, ["https://x/missing.jpg"] + urls)
    assert out.processed_image_count == 1
    assert any("download failed" in n and "missing.jpg" in n for n in out.notes)


def test_the_photo_model_failing_is_an_error(fakes):
    urls = serve(fakes, 1)
    fakes.detector.error = RuntimeError("CUDA out of memory")
    with pytest.raises(ia.ImageAnalysisError, match="photo model failed"):
        run(fakes, urls)


def test_without_clip_photos_are_still_analysed_and_it_is_noted(fakes, monkeypatch):
    urls = serve(fakes, 1)
    monkeypatch.setattr(ia, "get_scene_model", lambda: None)
    monkeypatch.setattr(ia, "_scenes_error", "OSError: offline")
    fakes.detector.boxes = {0: [det("lift")]}
    out = ia.analyze_images(ImageAnalysisInput(location_id="l", location_name="P", image_urls=urls),
                            detector=fakes.detector)
    assert out.features["lift_or_elevator_sign"].detected
    assert any("CLIP" in n and "offline" in n for n in out.notes)


# ── detections + scene -> features ──────────────────────────────────────

def feats(scene, *labels):
    return {k: v[:2] for k, v in ia.features_in_photo(scene, [det(l) for l in labels]).items()}


def test_direct_classes():
    assert feats("interior", "lift", "handrail") == {"lift_or_elevator_sign": (True, 0.8), "handrail": (True, 0.8)}
    assert feats("exterior", "accessible_parking_sign") == {"accessible_parking_sign": (True, 0.8)}
    assert feats("interior", "escalator", "door") == {}                  # an escalator is not a lift


def test_a_wheelchair_symbol_means_what_its_scene_says():
    assert feats("restroom", "wheelchair_symbol") == {"accessible_toilet_sign": (True, 0.8)}
    assert feats("parking", "wheelchair_symbol") == {"accessible_parking_sign": (True, 0.8)}
    assert feats("interior", "wheelchair_symbol") == {}
    assert feats(None, "wheelchair_symbol") == {}


def test_an_entrance_with_a_ramp_is_step_free():
    assert feats("entrance", "ramp")["accessible_entrance"] == (True, 0.8)
    assert feats(None, "door", "ramp", "stairs")["accessible_entrance"] == (True, 0.8)
    assert "accessible_entrance" not in feats("interior", "ramp")


def test_an_entrance_with_only_steps_is_weak_evidence_against():
    assert feats("exterior", "stairs")["accessible_entrance"] == (False, ia.ABSENT_CONFIDENCE)
    assert "accessible_entrance" not in feats("exterior", "stairs", "lift")
    assert "accessible_entrance" not in feats("stairs", "stairs")


def test_seeing_a_feature_beats_not_seeing_it_elsewhere():
    per_photo = [("u1", ia.features_in_photo("exterior", [det("stairs", 0.9)])),
                 ("u2", ia.features_in_photo("entrance", [det("ramp", 0.7)]))]
    entrance = ia.combine(per_photo)["accessible_entrance"]
    assert entrance.detected and entrance.source_images == ["u2"]


def test_several_photos_give_the_best_confidence_first():
    per_photo = [("u1", ia.features_in_photo("interior", [det("lift", 0.5)])),
                 ("u2", ia.features_in_photo("interior", [det("lift", 0.9)]))]
    lift = ia.combine(per_photo)["lift_or_elevator_sign"]
    assert lift.confidence == 0.9 and lift.source_images == ["u2", "u1"]


# ── how the orchestrator turns this into evidence ──────────────────────

def test_findings_become_scored_observations_with_what_was_seen():
    from app.services.assessment import image_observations
    features = ia.combine([("u1", ia.features_in_photo("entrance", [det("ramp", 0.9)])),
                           ("u2", ia.features_in_photo("exterior", [det("stairs", 0.9)]))])
    out = ImageAnalysisOutput(location_id="loc_1", features=features, processed_image_count=2)
    obs = {o.feature: o for o in image_observations(out)}
    assert set(obs) == {"ramp", "stairs", "accessible_entrance"}
    assert obs["ramp"].status == "detected" and obs["ramp"].evidence == "yolo: Photo 1: ramp (90%) (u1)"


def test_findings_without_descriptions_keep_the_old_evidence_format():
    from app.services.assessment import image_observations
    out = ImageAnalysisOutput(location_id="l", processed_image_count=1, features={
        "ramp": FeatureFinding(detected=True, confidence=0.7, source_images=["a", "b", "c"], detection_method="yolo")})
    assert image_observations(out)[0].evidence == "yolo: a, b"


def test_weak_boxes_do_not_count_but_doors_need_less():
    assert ia.confident("ramp", 0.5) and not ia.confident("ramp", 0.39)
    assert ia.confident("door", 0.42) and not ia.confident("stairs", 0.42)
