"""
Image Analysis Agent: our own vision models, no LLM.

Looks at photos of a place (provable Wikimedia Commons photos and the
official website's photos, collected by the Web Evidence agent) and
reports which accessibility features are VISIBLE in them.

Per photo, cheapest checks first:
  1. Download (960 px Commons thumbnails; originals only as a fallback).
  2. OpenCV / pixel checks: too small or too blurry -> rejected; near-
     duplicates (perceptual hash) -> analysed once.
  3. CLIP (zero-shot): which SCENE is it (entrance, exterior, interior,
     stairs, restroom, parking, lift) or is it something we cannot use
     (a portrait, food, a logo, a document, a map, an exhibit)? Rejected
     photos are listed in the report with the reason.
  4. YOLOv8 fine-tuned on public accessibility datasets (Step 3,
     scripts/train_yolo.py): ramps, stairs, handrails, lifts, escalators,
     doors, wheelchair symbols, disabled-parking signs, with boxes.
  5. Detections + scene -> features:
       ramp / stairs / handrail / lift / parking sign -> that feature
       wheelchair symbol in a restroom scene -> accessible toilet sign,
                         in a parking scene  -> accessible parking sign
       an entrance (scene or door) with a ramp       -> step-free entrance
       an entrance with steps and no ramp or lift    -> step-free entrance
                         NOT seen, with low confidence (one photo is one angle)
     Nothing seen -> detected=None ("not verified"), never "absent".

Failures: no URLs -> empty result. Some downloads fail -> carry on (noted).
Every download fails, or the photo model is missing -> ImageAnalysisError,
so the orchestrator records a warning and does not cache the assessment.
If CLIP cannot be loaded the photos are still analysed, without scenes
(noted): symbols then count only as parking signs when YOLO says so.

No database access in this file (see contracts.py).
"""

import io
import re
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import requests

from app.agents.contracts import (
    ACCESSIBILITY_FEATURE_CLASSES,
    Detection,
    FeatureFinding,
    ImageAnalysisInput,
    ImageAnalysisOutput,
    PhotoAnalysis,
)
from app.http_utils import USER_AGENT, Throttle

MAX_IMAGES = 12                # photos analysed per place
THUMB_WIDTH = 960              # a standard Wikimedia thumbnail step
MAX_IMAGE_BYTES = 5_000_000
DOWNLOAD_TIMEOUT = 20
MAX_RETRY_AFTER = 10           # seconds we are willing to wait once on HTTP 429
MIN_SIDE = 200                 # px; smaller photos show too little
BLUR_MIN = 25.0                # variance of the Laplacian below this = blurred
DUPLICATE_DISTANCE = 6         # perceptual-hash bits; closer = the same photo
RELEVANCE_MIN = 0.45           # CLIP share of "a building / its facilities"
DETECT_CONF = 0.5              # YOLO box confidence needed to count as evidence
# Lower bar for doors: a door only tells us the photo shows an entrance.
# (First run on Pune photos, Dec 8: wrong boxes came at 0.37-0.39 - a
# floor block as "ramp", a balcony as "stairs" - so 0.35 was too low.)
CLASS_CONF = {"door": 0.4}
ABSENT_CONFIDENCE = 0.4        # "entrance with steps only": one angle, weak evidence
DETECTION_METHOD = "yolo"

BACKEND = Path(__file__).resolve().parents[2]
YOLO_WEIGHTS = BACKEND / "models" / "yolo" / "accessibility.pt"
CLIP_MODEL = "openai/clip-vit-base-patch32"

wikimedia_throttle = Throttle(1.0)


class ImageAnalysisError(RuntimeError):
    """The photos could not be analysed at all (download or model failure)."""


# ── downloading ────────────────────────────────────────────────────────────
_COMMONS_ORIGINAL = re.compile(
    r"^https://upload\.wikimedia\.org/wikipedia/commons/([0-9a-f])/([0-9a-f]{2})/([^/?#]+)$")


def canonical_url(url: str) -> str:
    """The URL without fragment, and for Wikimedia without query string: the
    Commons API appends tracking parameters (?utm_source=...) to file URLs;
    they are not part of the file's address and stop the thumbnail rewrite
    from matching. Other hosts keep their query (an image CDN may need it:
    photos from web image search)."""
    parts = urlsplit(url.strip())
    query = "" if parts.netloc.endswith("wikimedia.org") else parts.query
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, ""))


def thumbnail_url(url: str, width: int = THUMB_WIDTH) -> str:
    """Commons original -> its thumbnail URL (served from Wikimedia's cache,
    unlike originals). Other URLs are returned as canonical_url gives them."""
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


# ── the models (loaded once; tests pass fakes) ──────────────────────────
SCENES = {
    "entrance": "a photo of the entrance of a building",
    "exterior": "a photo of the outside of a building",
    "interior": "a photo of the inside of a building, a hall or a corridor",
    "stairs": "a photo of a staircase or steps",
    "restroom": "a photo of a public restroom or toilet",
    "parking": "a photo of a parking lot",
    "lift": "a photo of an elevator",
}
NOT_USABLE = {
    "a portrait": "a portrait photo of a person",
    "food": "a photo of food or a dish",
    "a logo or text": "a logo, a poster or a page of text",
    "a plaque": "an information plaque or notice board covered in text",
    "a map or plan": "a map or a floor plan",
    "artwork": "a painting, a drawing or an artwork",
    "an exhibit or object": "a close-up photo of an object or a museum exhibit",
    "a crowd or event": "a crowd of people at an event",
}


class SceneModel:
    """CLIP zero-shot: scene of a photo, and how likely it is usable at all."""

    def __init__(self, name: str = CLIP_MODEL, device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(name)
        self.prompts = list(SCENES.values()) + list(NOT_USABLE.values())

    def classify(self, images) -> list[tuple[str, float, str]]:
        """[(best scene, relevance = P(any scene), best non-usable label)] per image."""
        import torch
        with torch.no_grad():
            batch = self.processor(text=self.prompts, images=images, return_tensors="pt", padding=True).to(self.device)
            probs = self.model(**batch).logits_per_image.softmax(dim=-1).cpu().tolist()
        scene_keys, other_keys = list(SCENES), list(NOT_USABLE)
        out = []
        for p in probs:
            scene_p, other_p = p[:len(scene_keys)], p[len(scene_keys):]
            scene = scene_keys[max(range(len(scene_p)), key=scene_p.__getitem__)]
            other = other_keys[max(range(len(other_p)), key=other_p.__getitem__)]
            out.append((scene, float(sum(scene_p)), other))
        return out


class Detector:
    """The fine-tuned YOLOv8 photo model."""

    def __init__(self, weights: Path = YOLO_WEIGHTS):
        if not Path(weights).exists():
            raise FileNotFoundError(f"photo model not trained yet ({weights.name} missing): "
                                    "run scripts/prepare_yolo_data.py and scripts/train_yolo.py")
        from ultralytics import YOLO
        self.model = YOLO(str(weights))

    def detect(self, images) -> list[list[Detection]]:
        floor = min([DETECT_CONF, *CLASS_CONF.values()])
        results = self.model.predict(images, conf=floor, verbose=False)
        out = []
        for r in results:
            names = r.names
            out.append([Detection(label=str(names[int(c)]), confidence=round(float(p), 3),
                                  box=[round(float(v), 4) for v in xyxy])
                        for c, p, xyxy in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxyn.tolist())
                        if confident(str(names[int(c)]), float(p))])
        return out


def confident(label: str, confidence: float) -> bool:
    return confidence >= CLASS_CONF.get(label, DETECT_CONF)


_detector = None
_scenes = None
_scenes_error = ""


def get_detector() -> Detector:
    global _detector
    if _detector is None:
        _detector = Detector()
    return _detector


def get_scene_model():
    """CLIP, or None (with the reason in _scenes_error) if it cannot be loaded."""
    global _scenes, _scenes_error
    if _scenes is None and not _scenes_error:
        try:
            _scenes = SceneModel()
        except Exception as e:                      # no internet for the first download, no torch, ...
            _scenes_error = f"{type(e).__name__}: {str(e)[:120]}"
    return _scenes


# ── pixel checks ───────────────────────────────────────────────────────────
def open_image(data: bytes):
    """bytes -> (RGB PIL image or None, reason when rejected)."""
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        return None, "not a readable image"
    if img.mode == "P" and "transparency" in img.info:
        img = img.convert("RGBA")                     # avoids PIL's palette-transparency warning
    img = img.convert("RGB")
    if min(img.size) < MIN_SIDE:
        return None, f"too small ({img.size[0]}x{img.size[1]} px)"
    blur = sharpness(img)
    if blur is not None and blur < BLUR_MIN:
        return None, f"too blurry (sharpness {blur:.0f})"
    return img, ""


def sharpness(img) -> float | None:
    """Variance of the Laplacian (OpenCV) on a 512 px greyscale copy."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    small = img.copy()
    small.thumbnail((512, 512))
    grey = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def photo_hash(img):
    try:
        import imagehash
        return imagehash.phash(img)
    except ImportError:
        return None


# ── detections + scene -> features ────────────────────────────────────────
DIRECT = {"ramp": "ramp", "stairs": "stairs", "handrail": "handrail", "lift": "lift_or_elevator_sign",
          "accessible_parking_sign": "accessible_parking_sign"}
ENTRANCE_SCENES = {"entrance", "exterior"}


def features_in_photo(scene: str | None, detections: list[Detection]) -> dict[str, tuple[bool, float, str]]:
    """feature -> (detected?, confidence, what was seen) for ONE photo."""
    best: dict[str, float] = {}
    for d in detections:
        best[d.label] = max(best.get(d.label, 0.0), d.confidence)
    found: dict[str, tuple[bool, float, str]] = {}

    def add(feature, detected, confidence, what):
        if feature not in found or confidence > found[feature][1]:
            found[feature] = (detected, round(confidence, 3), what)

    for label, feature in DIRECT.items():
        if label in best:
            add(feature, True, best[label], label.replace("_", " "))
    if "wheelchair_symbol" in best:
        if scene == "restroom":
            add("accessible_toilet_sign", True, best["wheelchair_symbol"], "wheelchair symbol in a restroom")
        elif scene == "parking":
            add("accessible_parking_sign", True, best["wheelchair_symbol"], "wheelchair symbol in a parking area")
    at_entrance = scene in ENTRANCE_SCENES or "door" in best
    if at_entrance and "ramp" in best:
        add("accessible_entrance", True, min(best["ramp"], 0.85), "entrance with a ramp")
    elif at_entrance and "stairs" in best and "lift" not in best:
        add("accessible_entrance", False, min(best["stairs"], ABSENT_CONFIDENCE), "entrance with steps and no ramp")
    return found


def combine(per_photo: list[tuple[str, dict[str, tuple[bool, float, str]]]]) -> dict[str, FeatureFinding]:
    """Per-photo findings -> one finding per feature. Seeing a feature in one
    photo beats not seeing it in another (a side entrance can have steps
    while the main one is ramped)."""
    claims: dict[str, dict[bool, list[tuple[float, int, str]]]] = {}
    for k, (_, found) in enumerate(per_photo, start=1):
        for feature, (detected, conf, what) in found.items():
            claims.setdefault(feature, {}).setdefault(detected, []).append((conf, k, what))
    features: dict[str, FeatureFinding] = {}
    for key in ACCESSIBILITY_FEATURE_CLASSES:
        by_status = claims.get(key, {})
        detected = True if True in by_status else False if False in by_status else None
        if detected is None:
            features[key] = FeatureFinding(detected=None, confidence=None, source_images=[])
            continue
        items = sorted(by_status[detected], key=lambda t: -t[0])
        photos = list(dict.fromkeys(k for _, k, _ in items))
        features[key] = FeatureFinding(
            detected=detected, confidence=items[0][0],
            source_images=[per_photo[k - 1][0] for k in photos],
            detection_method=DETECTION_METHOD,
            descriptions=[f"Photo {k}: {what} ({conf:.0%})" for conf, k, what in items],
        )
    return features


# ── the agent ──────────────────────────────────────────────────────────────
def _empty(location_id: str, notes: list[str], photos=None) -> ImageAnalysisOutput:
    return ImageAnalysisOutput(
        location_id=location_id,
        features={k: FeatureFinding(detected=None, confidence=None, source_images=[])
                  for k in ACCESSIBILITY_FEATURE_CLASSES},
        processed_image_count=0, notes=notes, photos=photos or [],
    )


def analyze_images(input: ImageAnalysisInput, detector=None, scene_model=None) -> ImageAnalysisOutput:
    urls = list(dict.fromkeys(canonical_url(u) for u in input.image_urls if u and u.strip()))
    if not urls:
        return _empty(input.location_id, ["no photos to analyse"])

    photos: list[PhotoAnalysis] = []
    kept: list[tuple[str, object]] = []                 # (url, image)
    notes: list[str] = []
    hashes = []
    downloaded = 0
    for url in urls:
        if len(kept) == MAX_IMAGES:
            break
        try:
            data, _ = download_image(url)
        except ValueError as e:
            notes.append(f"skipped (download failed: {e}) [{url}]")
            continue
        downloaded += 1
        img, why = open_image(data)
        if img is None:
            photos.append(PhotoAnalysis(url=url, kept=False, reason=why))
            continue
        h = photo_hash(img)
        if h is not None and any(h - other <= DUPLICATE_DISTANCE for other in hashes):
            photos.append(PhotoAnalysis(url=url, kept=False, reason="a near-duplicate of another photo"))
            continue
        if h is not None:
            hashes.append(h)
        kept.append((url, img))
    if not downloaded:
        raise ImageAnalysisError(f"none of the {len(urls)} photos could be downloaded: " + "; ".join(notes))

    try:
        detector = detector or get_detector()
    except Exception as e:
        raise ImageAnalysisError(str(e)) from e
    scene_model = scene_model if scene_model is not None else get_scene_model()
    if scene_model is None and kept:
        notes.append(f"scene filter (CLIP) unavailable ({_scenes_error}): photos analysed without it")

    scenes = scene_model.classify([img for _, img in kept]) if scene_model is not None and kept else \
        [(None, None, "")] * len(kept)
    usable = []
    for (url, img), (scene, relevance, other) in zip(kept, scenes):
        if relevance is not None and relevance < RELEVANCE_MIN:
            photos.append(PhotoAnalysis(url=url, kept=False, scene=scene, relevance=round(relevance, 3),
                                        reason=f"looks like {other}, not the building"))
            continue
        usable.append((url, img, scene, relevance))

    try:
        detections = detector.detect([img for _, img, _, _ in usable]) if usable else []
    except Exception as e:
        raise ImageAnalysisError(f"photo model failed: {type(e).__name__}: {e}") from e

    per_photo = []
    for (url, _, scene, relevance), found_boxes in zip(usable, detections):
        photos.append(PhotoAnalysis(url=url, kept=True, scene=scene,
                                    relevance=None if relevance is None else round(relevance, 3),
                                    detections=found_boxes))
        per_photo.append((url, features_in_photo(scene, found_boxes)))
    for k, p in enumerate([p for p in photos if p.kept], start=1):
        seen = ", ".join(f"{d.label} {d.confidence:.0%}" for d in p.detections) or "nothing of interest"
        notes.append(f"Photo {k} ({p.scene or 'scene unknown'}): {seen} [{p.url}]")
    for p in photos:
        if not p.kept:
            notes.append(f"rejected: {p.reason} [{p.url}]")

    return ImageAnalysisOutput(
        location_id=input.location_id,
        features=combine(per_photo),
        processed_image_count=len(usable),
        notes=notes,
        photos=photos,
    )


def check_photo(data: bytes, detector=None, scene_model=None) -> dict:
    """One uploaded photo through the same steps as the agent (quality check,
    CLIP scene filter, our YOLO model): {"kept", "reason", "scene",
    "relevance", "detections", "findings"}; findings: feature -> (detected?,
    confidence, what was seen). Nothing is stored."""
    if len(data) > MAX_IMAGE_BYTES:
        return {"kept": False, "reason": f"larger than {MAX_IMAGE_BYTES // 1_000_000} MB", "scene": None,
                "relevance": None, "detections": [], "findings": {}}
    img, why = open_image(data)
    if img is None:
        return {"kept": False, "reason": why, "scene": None, "relevance": None, "detections": [], "findings": {}}
    try:
        detector = detector or get_detector()
    except Exception as e:
        raise ImageAnalysisError(str(e)) from e
    scene_model = scene_model if scene_model is not None else get_scene_model()
    scene, relevance, other = scene_model.classify([img])[0] if scene_model is not None else (None, None, "")
    if relevance is not None and relevance < RELEVANCE_MIN:
        return {"kept": False, "reason": f"looks like {other}, not a building or its facilities", "scene": scene,
                "relevance": round(relevance, 3), "detections": [], "findings": {}}
    boxes = detector.detect([img])[0]
    return {"kept": True, "reason": "", "scene": scene, "relevance": None if relevance is None else round(relevance, 3),
            "detections": boxes, "findings": features_in_photo(scene, boxes)}


if __name__ == "__main__":
    # Live test: python -m app.agents.image_analysis "Place name" URL [URL ...]
    import sys
    if len(sys.argv) < 3:
        sys.exit('usage: python -m app.agents.image_analysis "Place name" IMAGE_URL [IMAGE_URL ...]')
    out = analyze_images(ImageAnalysisInput(location_id="loc_try", location_name=sys.argv[1], image_urls=sys.argv[2:]))
    print(out.model_dump_json(indent=2))
