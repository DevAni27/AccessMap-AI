"""
See what the photo agent (CLIP scene check + our YOLOv8) finds for each
benchmark place (Step 3 gate). No database: uses the photo URLs in the
latest evidence run (data/evidence_runs/), downloads them and runs the real
Image Analysis agent. Photos with boxes drawn are saved to
data/yolo/preview/<date-time>/ so you can look at them.

    python scripts/try_photo_model.py
    python scripts/try_photo_model.py --only coep,phoenix,shaniwar_wada
    python scripts/try_photo_model.py --conf 0.25        # show weaker detections too
"""

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents import image_analysis as ia
from app.agents.contracts import ImageAnalysisInput

BACKEND = Path(__file__).resolve().parents[1]
RUNS = BACKEND / "data" / "evidence_runs"
PREVIEW = BACKEND / "data" / "yolo" / "preview"
COLOURS = {"ramp": (22, 163, 74), "stairs": (220, 38, 38), "handrail": (37, 99, 235), "lift": (147, 51, 234),
           "escalator": (100, 116, 139), "wheelchair_symbol": (14, 165, 233),
           "accessible_parking_sign": (234, 179, 8), "door": (249, 115, 22)}


def latest_run() -> Path | None:
    runs = sorted(d for d in RUNS.iterdir() if d.is_dir() and d.name.count("-") == 1) if RUNS.exists() else []
    return runs[-1] if runs else None


def photo_urls(dump: dict) -> list[str]:
    urls = list((dump.get("evidence") or {}).get("image_urls", []))
    urls += [p["url"] for p in (dump.get("official_website") or {}).get("photos", [])][:6]
    return list(dict.fromkeys(urls))


def save_preview(folder: Path, key: str, k: int, url: str, detections) -> None:
    from PIL import Image, ImageDraw
    try:
        data, _ = ia.download_image(url)
    except ValueError:
        return
    img = Image.open(io.BytesIO(data)).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for d in detections:
        x1, y1, x2, y2 = d.box
        c = COLOURS.get(d.label, (0, 0, 0))
        draw.rectangle([x1 * w, y1 * h, x2 * w, y2 * h], outline=c, width=max(2, w // 250))
        draw.text((x1 * w + 4, y1 * h + 2), f"{d.label} {d.confidence:.0%}", fill=c)
    folder.mkdir(parents=True, exist_ok=True)
    img.save(folder / f"{key}_{k}.jpg", quality=85)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--only")
    ap.add_argument("--conf", type=float, help=f"detection threshold (default {ia.DETECT_CONF}; doors {ia.CLASS_CONF.get("door")})")
    args = ap.parse_args()
    if args.conf:
        ia.DETECT_CONF = args.conf
    run = Path(args.run) if args.run else latest_run()
    if not run or not run.exists():
        sys.exit("No evidence run found: run scripts/evidence_report.py first.")
    dumps = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(run.glob("*.json"))]
    if args.only:
        keep = set(args.only.split(","))
        dumps = [d for d in dumps if d["key"] in keep]

    folder = PREVIEW / time.strftime("%Y%m%d-%H%M")       # one folder per run: old previews never mix in
    t0 = time.time()
    ia.get_detector()
    scenes = ia.get_scene_model()
    print(f"evidence: {run.name}   models loaded in {time.time() - t0:.0f} s"
          f"{'' if scenes else '   WARNING: CLIP unavailable: ' + ia._scenes_error}")

    with_findings = analysed = 0
    for dump in dumps:
        urls = photo_urls(dump)
        print(f"\n{dump['name']}: {len(urls)} photos")
        if not urls:
            continue
        try:
            out = ia.analyze_images(ImageAnalysisInput(location_id=dump["key"], location_name=dump["name"], image_urls=urls))
        except ia.ImageAnalysisError as e:
            print(f"   FAILED: {str(e)[:300]}")
            continue
        analysed += out.processed_image_count
        kept = [p for p in out.photos if p.kept]
        for k, p in enumerate(kept, start=1):
            found = ", ".join(f"{d.label} {d.confidence:.0%}" for d in p.detections) or "-"
            print(f"   photo {k}: {p.scene or '?':9} {found}")
            if p.detections:
                save_preview(folder, dump["key"], k, p.url, p.detections)
        for p in out.photos:
            if not p.kept:
                print(f"   rejected: {p.reason}")
        feats = {k: f for k, f in out.features.items() if f.detected is not None}
        with_findings += bool(feats)
        for key, f in feats.items():
            print(f"   => {'YES' if f.detected else 'NO '} {key} ({f.confidence:.0%}) {f.descriptions[0]}")
    print(f"\n{with_findings}/{len(dumps)} places with photo findings; {analysed} photos analysed; "
          f"boxes drawn in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
