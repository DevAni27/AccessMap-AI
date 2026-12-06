"""
Image Analysis Agent.

Looks at photos of a place (Wikimedia Commons, collected by the Web Evidence
agent) and reports which accessibility features are VISIBLE in them.

Design decisions:
  * Zero-shot vision model (Gemini), not a trained detector. The original
    plan had a fine-tuned YOLOv8 for 5 classes; there is no labelled data of
    Indian buildings to train it on, and a detector trained on someone
    else's photos would report confident nonsense here. detection_method
    is therefore always "vlm".
  * ONE Gemini call per place with all photos together (free-tier quota).
  * Photos are downloaded as 960 px Commons thumbnails (originals can be
    10+ MB); if a thumbnail is unavailable the original is used, size-capped.
  * Commons search is loose, so the model first says for every photo whether
    it really shows THIS place. Findings from rejected photos are dropped.
  * Every finding must name the photo it comes from; findings about photos
    that do not exist, unknown features, unknown statuses or confidence
    below MIN_CONFIDENCE are dropped.
  * "absent" is accepted only when the model says the relevant spot is fully
    visible, and its confidence is capped at ABSENT_MAX_CONFIDENCE: a photo
    shows one angle, never the whole building. Nothing seen -> detected=None
    ("not verified"), never "absent".
  * Failures: no URLs -> empty result. Some downloads fail -> carry on with
    the rest (noted). Every download fails, or Gemini fails / answers
    garbage -> ImageAnalysisError, so the orchestrator records a warning and
    does not cache the assessment (a retry tries again).

No database access in this file (see contracts.py).
"""

import math
import re
import time
from urllib.parse import urlsplit, urlunsplit

import requests

from app.agents.contracts import (
    ACCESSIBILITY_FEATURE_CLASSES,
    FeatureFinding,
    ImageAnalysisInput,
    ImageAnalysisOutput,
)
from app.http_utils import USER_AGENT, Throttle
from app.llm_client import LLMError, generate_json

MAX_IMAGES = 4                 # photos sent to the model per place
THUMB_WIDTH = 960              # a standard Wikimedia thumbnail step
MAX_IMAGE_BYTES = 5_000_000
DOWNLOAD_TIMEOUT = 20
MIN_CONFIDENCE = 0.3
ABSENT_MAX_CONFIDENCE = 0.6
DETECTION_METHOD = "vlm"
MAX_RETRY_AFTER = 10           # seconds we are willing to wait once on HTTP 429

wikimedia_throttle = Throttle(1.0)


class ImageAnalysisError(RuntimeError):
    """The photos could not be analysed at all (download or model failure)."""


# Wording written for photos (the text-oriented descriptions in features.py
# talk about what a snippet "states"). Keys are ACCESSIBILITY_FEATURE_CLASSES.
VISUAL_FEATURES: dict[str, str] = {
    "ramp": "a sloped ramp a wheelchair can use, at an entrance or inside the building",
    "stairs": "steps or a staircase on the way into the building or between its main areas "
              "(a BARRIER: report it as present when you see steps)",
    "handrail": "a handrail or grab rail along steps, a ramp or a walkway",
    "accessible_entrance": "an entrance a wheelchair user can pass without climbing steps: "
                           "level with the ground, ramped, or served by a lift",
    "lift_or_elevator_sign": "a passenger lift / elevator, its doors, or a sign pointing to it "
                             "(an escalator is NOT a lift)",
    "accessible_toilet_sign": "a toilet door or sign showing the wheelchair (accessibility) symbol",
    "accessible_parking_sign": "a parking bay or sign marked with the wheelchair symbol, "
                               "or a marked drop-off point at the entrance",
    "pathway_obstruction": "something blocking the walking route for a wheelchair: parked vehicles, "
                           "vendors, broken paving, a high kerb, poles or debris "
                           "(a BARRIER: report it as present when you see it)",
}
assert set(VISUAL_FEATURES) == set(ACCESSIBILITY_FEATURE_CLASSES)


# ── downloading ────────────────────────────────────────────────────────────
_COMMONS_ORIGINAL = re.compile(
    r"^https://upload\.wikimedia\.org/wikipedia/commons/([0-9a-f])/([0-9a-f]{2})/([^/?#]+)$")


def canonical_url(url: str) -> str:
    """The URL without query string or fragment. The Commons API appends
    tracking parameters (?utm_source=...) to file URLs; they are not part
    of the file's address and stop the thumbnail rewrite from matching."""
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def thumbnail_url(url: str, width: int = THUMB_WIDTH) -> str:
    """Commons original -> its thumbnail URL (served from Wikimedia's cache,
    unlike originals). Other URLs are returned without query string."""
    url = canonical_url(url)
    m = _COMMONS_ORIGINAL.match(url)
    if not m:
        return url
    a, ab, name = m.groups()
    return f"https://upload.wikimedia.org/wikipedia/commons/thumb/{a}/{ab}/{name}/{width}px-{name}"


def sniff_mime(data: bytes) -> str | None:
    """Mime type from the file's first bytes (headers can lie)."""
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _retry_after(value) -> float:
    try:
        return min(max(float(value), 1.0), MAX_RETRY_AFTER)
    except (TypeError, ValueError):
        return 3.0


def _fetch(url: str) -> bytes:
    """The file's bytes. On HTTP 429 (rate limited) waits once, as the
    server asks (Retry-After, capped), and tries again."""
    for attempt in range(2):
        wikimedia_throttle.wait()
        with requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=DOWNLOAD_TIMEOUT, stream=True) as r:
            if r.status_code == 429 and attempt == 0:
                time.sleep(_retry_after(r.headers.get("Retry-After")))
                continue
            r.raise_for_status()
            chunks, size = [], 0
            for chunk in r.iter_content(65536):
                size += len(chunk)
                if size > MAX_IMAGE_BYTES:
                    raise ValueError(f"larger than {MAX_IMAGE_BYTES // 1_000_000} MB")
                chunks.append(chunk)
            return b"".join(chunks)
    raise ValueError("rate limited (HTTP 429) twice")


def download_image(url: str) -> tuple[bytes, str]:
    """(bytes, mime type). Tries the thumbnail first, then the original
    (Commons refuses thumbnails wider than a small original). Raises
    ValueError naming what went wrong with EACH attempt, so a failure can be
    diagnosed (e.g. "thumbnail: HTTP 429; original: HTTP 429")."""
    original = canonical_url(url)
    attempts = [("thumbnail", thumbnail_url(original))]
    if attempts[0][1] != original:
        attempts.append(("original", original))
    reasons = []
    for label, candidate in attempts:
        try:
            data = _fetch(candidate)
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else "?"
            reasons.append(f"{label}: HTTP {code}")
            continue
        except (requests.RequestException, ValueError) as e:
            reasons.append(f"{label}: {type(e).__name__}: {e}")
            continue
        mime = sniff_mime(data)
        if mime:
            return data, mime
        reasons.append(f"{label}: not a JPEG/PNG/WebP image")
    raise ValueError("; ".join(reasons))


# ── the model call ─────────────────────────────────────────────────────────
def build_prompt(location_name: str, photo_count: int) -> str:
    features = "\n".join(f"- {key}: {text}" for key, text in VISUAL_FEATURES.items())
    return f"""You check photos of ONE place for wheelchair-accessibility features.

PLACE: {location_name}, Pune, India
PHOTOS: {photo_count}, each preceded by its label "Photo 1", "Photo 2", ...

FEATURES (use these exact keys):
{features}

STEP 1. For every photo decide "shows_place": true only if it is a real photograph of this place's building, entrance, grounds or interior. false for maps, floor plans, logos, drawings, paintings, documents, close-ups of objects or exhibits, crowds where the building is not visible, or a different place.

STEP 2. For photos with shows_place true, report the features you can SEE in that photo:
- "present": the feature is clearly visible.
- "absent": ONLY when the photo clearly shows the whole spot where the feature would be and it is plainly missing (e.g. the main entrance is fully visible and reachable only by steps -> accessible_entrance absent). A feature that is simply not in the frame is NOT absent: leave it out.
- confidence: 0.9 clearly visible and unambiguous; 0.6 likely but small, partly hidden or unclear; 0.3 a weak hint. Do not report anything below 0.3.
- "what": at most 15 words describing what you see.
Report only what is visible in the photos. Do not use anything you know about the place from elsewhere.

Return JSON only, in this shape:
{{"photos": [{{"photo": 1, "shows_place": true, "description": "<at most 12 words>"}}],
 "findings": [{{"feature": "ramp", "photo": 1, "status": "present", "confidence": 0.9, "what": "<at most 15 words>"}}]}}"""


def _photo_number(value, photo_count: int) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value != int(value) or not 1 <= int(value) <= photo_count:
        return None
    return int(value)


def _confidence(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        c = float(value)
    except (TypeError, ValueError):
        return None
    return c if math.isfinite(c) and 0.0 <= c <= 1.0 else None


def parse_answer(answer, urls: list[str]) -> tuple[dict[str, FeatureFinding], list[str]]:
    """Model answer -> (findings per feature, notes). `urls[k-1]` is photo k.
    Raises ImageAnalysisError if the answer is not the expected shape at all."""
    if not isinstance(answer, dict) or not isinstance(answer.get("photos"), list):
        raise ImageAnalysisError("the vision model's answer has no 'photos' list")
    n = len(urls)

    accepted: set[int] = set()
    notes: list[str] = []
    seen: set[int] = set()
    for p in answer["photos"]:
        if not isinstance(p, dict):
            continue
        k = _photo_number(p.get("photo"), n)
        if k is None or k in seen:
            continue
        seen.add(k)
        shows = p.get("shows_place") is True
        if shows:
            accepted.add(k)
        description = " ".join(str(p.get("description") or "").split())[:120]
        verdict = "shows the place" if shows else "REJECTED (does not show this place)"
        notes.append(f"Photo {k} {verdict}: {description or 'no description'} [{urls[k - 1]}]")
    for k in range(1, n + 1):
        if k not in seen:
            notes.append(f"Photo {k} REJECTED (the model gave no verdict) [{urls[k - 1]}]")

    # feature -> detected(True/False) -> list of (confidence, photo, what)
    claims: dict[str, dict[bool, list[tuple[float, int, str]]]] = {}
    findings = answer.get("findings")
    for f in findings if isinstance(findings, list) else []:
        if not isinstance(f, dict):
            continue
        feature = f.get("feature")
        status = f.get("status")
        k = _photo_number(f.get("photo"), n)
        c = _confidence(f.get("confidence"))
        if feature not in VISUAL_FEATURES or status not in ("present", "absent") or k not in accepted or c is None:
            continue
        if c < MIN_CONFIDENCE:
            continue
        present = status == "present"
        if not present:
            c = min(c, ABSENT_MAX_CONFIDENCE)
        what = " ".join(str(f.get("what") or "").split())[:120]
        claims.setdefault(feature, {}).setdefault(present, []).append((c, k, what))

    features: dict[str, FeatureFinding] = {}
    for key in ACCESSIBILITY_FEATURE_CLASSES:
        by_status = claims.get(key, {})
        # Seeing a feature in one photo beats not seeing it in another: a
        # building can have a stepped side entrance and a ramped main one.
        detected = True if True in by_status else False if False in by_status else None
        if detected is None:
            features[key] = FeatureFinding(detected=None, confidence=None, source_images=[])
            continue
        items = sorted(by_status[detected], key=lambda t: -t[0])
        photos = list(dict.fromkeys(k for _, k, _ in items))
        features[key] = FeatureFinding(
            detected=detected,
            confidence=items[0][0],
            source_images=[urls[k - 1] for k in photos],
            detection_method=DETECTION_METHOD,
            descriptions=[f"Photo {k}: {what}" if what else f"Photo {k}" for _, k, what in items],
        )
    return features, notes


# ── the agent ──────────────────────────────────────────────────────────────
def _empty(location_id: str, notes: list[str]) -> ImageAnalysisOutput:
    return ImageAnalysisOutput(
        location_id=location_id,
        features={k: FeatureFinding(detected=None, confidence=None, source_images=[])
                  for k in ACCESSIBILITY_FEATURE_CLASSES},
        processed_image_count=0,
        notes=notes,
    )


def analyze_images(input: ImageAnalysisInput) -> ImageAnalysisOutput:
    urls = list(dict.fromkeys(canonical_url(u) for u in input.image_urls if u and u.strip()))
    if not urls:
        return _empty(input.location_id, ["no photos to analyse"])

    images: list[tuple[bytes, str]] = []
    used: list[str] = []
    notes: list[str] = []
    for url in urls:
        if len(images) == MAX_IMAGES:
            break
        try:
            images.append(download_image(url))
            used.append(url)
        except ValueError as e:
            notes.append(f"skipped (download failed: {e}) [{url}]")
    if not images:
        raise ImageAnalysisError(f"none of the {len(urls)} photos could be downloaded: " + "; ".join(notes))

    try:
        answer = generate_json(build_prompt(input.location_name, len(images)), images=images)
    except LLMError as e:
        raise ImageAnalysisError(f"vision model failed: {e}") from e

    features, verdicts = parse_answer(answer, used)
    return ImageAnalysisOutput(
        location_id=input.location_id,
        features=features,
        processed_image_count=len(images),
        notes=verdicts + notes,
    )


if __name__ == "__main__":
    # Live test (internet + Gemini): python -m app.agents.image_analysis "Place name" URL [URL ...]
    import sys
    if len(sys.argv) < 3:
        sys.exit('usage: python -m app.agents.image_analysis "Place name" IMAGE_URL [IMAGE_URL ...]')
    out = analyze_images(ImageAnalysisInput(location_id="loc_try", location_name=sys.argv[1], image_urls=sys.argv[2:]))
    print(out.model_dump_json(indent=2))
