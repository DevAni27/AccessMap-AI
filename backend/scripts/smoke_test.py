"""
Pre-demo check: calls every feature of the RUNNING backend the way the
frontend does, and prints PASS / FAIL with timings. It also warms the models
up (text model, YOLO, CLIP, guideline retriever), so the first click in the
demo is fast. Read-only except --photo-evidence (adds a visitor report).

    # terminal 1:  uvicorn app.main:app
    python scripts/smoke_test.py
    python scripts/smoke_test.py --photo C:\\path\\to\\ramp.jpg     # a real photo for the photo model
"""

import argparse
import base64
import io
import sys
import time

import requests

API = "http://localhost:8000"
results: list[tuple[str, bool, str, float]] = []


def check(name: str, fn):
    t0 = time.time()
    try:
        detail = fn() or ""
        ok = True
    except Exception as e:                       # any failure is reported, the rest still runs
        detail, ok = f"{type(e).__name__}: {e}", False
    secs = time.time() - t0
    results.append((name, ok, str(detail), secs))
    print(f"  {'PASS' if ok else 'FAIL'}  {name:42} {secs:6.1f} s  {str(detail)[:90]}")


def get(path, **params):
    r = requests.get(f"{API}{path}", params=params, timeout=300)
    r.raise_for_status()
    return r


def post(path, timeout=300, **kw):
    r = requests.post(f"{API}{path}", timeout=timeout, **kw)
    r.raise_for_status()
    return r.json()


def synthetic_photo() -> bytes:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (800, 600), (215, 205, 190))
    d = ImageDraw.Draw(img)
    d.rectangle([450, 60, 680, 420], fill=(110, 75, 50))
    d.polygon([(60, 580), (520, 580), (520, 430), (60, 530)], fill=(165, 165, 165))
    for x in range(80, 520, 35):
        d.line([(x, 530 - (x - 60) * 0.2), (x, 450 - (x - 60) * 0.05)], fill=(50, 50, 50), width=4)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def main() -> int:
    global API
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=API)
    ap.add_argument("--photo", help="a real photo (entrance, ramp...) for the photo check")
    ap.add_argument("--place", default="Vishwakarma Institute of Technology", help="place used for the deep checks")
    args = ap.parse_args()
    API = args.api.rstrip("/")
    print(f"Checking {API}\n")

    places = []

    def list_places():
        places.extend(get("/places").json())
        assessed = [p for p in places if p["overall_score"] is not None]
        assert assessed, "no assessed places: run scripts/seed.py"
        return f"{len(assessed)} assessed places"
    check("Places list", list_places)
    if not places:
        print("\nThe backend is not reachable or has no places: start it with  uvicorn app.main:app")
        return 1
    by_name = {p["name"]: p for p in places}
    target = by_name.get(args.place) or next(p for p in places if p["overall_score"] is not None)
    tid = target["location_id"]

    check("Profiles", lambda: f"{len(get('/profiles').json())} profiles")
    check("Places ranked for a profile", lambda: f"top: {get('/places', profile='stroller').json()[0]['name']}")

    report = {}

    def latest():
        report.update(get(f"/locations/{tid}/assessment").json())
        s = report["scoring"]
        assert report.get("summary"), "no summary line"
        assert len(s.get("profiles") or []) == 3, "profile scores missing"
        return f"{target['name']}: {s['overall_score']:.0f} ({s['evidence_level']}), {len(report['observations'])} findings"
    check("Stored assessment + summary + profiles", latest)

    def every_place():
        bad = []
        for p in places:
            if p["overall_score"] is None:
                continue
            r = get(f"/locations/{p['location_id']}/assessment").json()
            if not r.get("summary") or not r["scoring"].get("profiles"):
                bad.append(p["name"])
        assert not bad, f"incomplete: {', '.join(bad)}"
        return "every assessed place opens"
    check("Every place page loads", every_place)

    def fixes():
        plan = get(f"/locations/{tid}/fixes", profile="wheelchair").json()
        quoted = sum(1 for f in plan["fixes"] if f.get("requirement"))
        return (f"{len(plan['fixes'])} fixes, {quoted} with a guideline quote, "
                f"{plan['current_score']:.0f} -> {plan['potential_score']:.0f}")
    check("What to fix (loads the guideline retriever)", fixes)

    def pdf():
        r = get(f"/locations/{tid}/report.pdf")
        assert r.content[:4] == b"%PDF"
        return f"{len(r.content) // 1024} KB"
    check("PDF report", pdf)

    def alternatives():
        a = get(f"/locations/{tid}/alternatives", radius_km=10, limit=5, better_only="false").json()
        return f"{len(a['alternatives'])} nearby places of the same kind"
    check("Nearby alternatives", alternatives)

    check("Feedback list", lambda: f"{len(get(f'/locations/{tid}/feedback').json())} visitor reports")

    def about():
        facts = get("/about/models").json()
        have = [k for k, v in facts.items() if v]
        assert "text_model" in have, "no text model results"
        return "has " + ", ".join(have)
    check("How it works: model facts + evaluation", about)

    data = open(args.photo, "rb").read() if args.photo else synthetic_photo()

    def photo():
        out = post("/photo-check", json={"image_base64": base64.b64encode(data).decode()})
        if not out["kept"]:
            return f"photo rejected: {out['reason']} (the models ran)"
        seen = ", ".join(f"{d['label']} {d['confidence']:.0%}" for d in out["detections"]) or "nothing detected"
        return f"scene {out['scene']}: {seen}"
    check("Photo check (loads YOLO + CLIP)", photo)

    def cached_search():
        r = post("/assess", json={"query": target["name"]}, timeout=600)
        return ("served from the stored assessment" if r.get("cached") else
                "re-assessed (stored one was stale or incomplete)") + f": {r['scoring']['overall_score']:.0f}"
    check("Search a stored place (loads the text model)", cached_search)

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed"
          + ("" if not failed else ": FIX " + ", ".join(r[0] for r in failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
