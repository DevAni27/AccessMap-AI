"""
Try the Image Analysis agent on real places. Needs internet + Gemini, no database.

    python scripts/try_images.py "Shaniwar Wada Pune"
    python scripts/try_images.py "Aga Khan Palace Pune" "Phoenix Marketcity Pune"
    python scripts/try_images.py --download-only "Ruby Hall Clinic Pune"
        only checks that every photo can be downloaded (no model call)

For each place: picks the Nominatim candidate (same rule as the app),
collects its Wikimedia Commons photos (Web Evidence agent), then shows what
the vision model said about every photo (kept / rejected) and the features
it reports. Uses ONE Gemini call per place.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests

from app.agents.contracts import ImageAnalysisInput, WebEvidenceInput
from app.agents.image_analysis import ImageAnalysisError, analyze_images, download_image, thumbnail_url
from app.agents.location_resolution import NOMINATIM_URL, PUNE_VIEWBOX, _build_osm_ref, choose_candidate
from app.agents.web_evidence import fetch_web_evidence
from app.http_utils import USER_AGENT, nominatim_throttle


def check_downloads(urls: list[str]) -> bool:
    ok = 0
    for u in urls:
        try:
            data, mime = download_image(u)
            ok += 1
            print(f"  OK    {len(data) // 1024:5d} KB {mime:10}  {thumbnail_url(u)}")
        except ValueError as e:
            print(f"  FAIL  {e}  <- {u}")
    print(f"\n{ok}/{len(urls)} photos downloaded\n")
    return ok == len(urls)


def run(query: str, download_only: bool = False) -> bool:
    print("=" * 78 + f"\n{query}\n" + "=" * 78)
    nominatim_throttle.wait()
    response = requests.get(NOMINATIM_URL, params={"q": query, "format": "jsonv2", "limit": 5,
                                                   "viewbox": PUNE_VIEWBOX, "bounded": 1},
                            headers={"User-Agent": USER_AGENT}, timeout=10)
    response.raise_for_status()
    results = response.json()
    if not results:
        print("Nominatim found nothing inside Pune.")
        return False
    picked = choose_candidate(results)
    name = picked["display_name"].split(",")[0].strip()
    print(f"Place: {name} ({_build_osm_ref(picked)})")

    evidence = fetch_web_evidence(WebEvidenceInput(
        location_id="loc_try", location_name=name, latitude=float(picked["lat"]),
        longitude=float(picked["lon"]), osm_ref=_build_osm_ref(picked)))
    print(f"Images: {evidence.source_status.get('images')}")
    if not evidence.image_urls:
        print("No photos to analyse.\n")
        return True
    if download_only:
        return check_downloads(evidence.image_urls)
    for u in evidence.image_urls:
        print("  -", thumbnail_url(u))

    try:
        out = analyze_images(ImageAnalysisInput(location_id="loc_try", location_name=name,
                                                image_urls=evidence.image_urls))
    except ImageAnalysisError as e:
        print(f"\nIMAGE ANALYSIS FAILED: {e}\n")
        return False

    print(f"\nPhotos looked at: {out.processed_image_count}")
    for note in out.notes:
        print("  ", note)
    found = {k: f for k, f in out.features.items() if f.detected is not None}
    print(f"\nFindings ({len(found)}):" + ("" if found else " none (nothing visible -> all 'not verified')"))
    for key, f in found.items():
        verdict = "PRESENT" if f.detected else "absent "
        print(f"  {verdict} {key:24} conf {f.confidence:.2f}  {'; '.join(f.descriptions)}")
    print()
    return True


if __name__ == "__main__":
    download_only = "--download-only" in sys.argv
    queries = [a for a in sys.argv[1:] if a != "--download-only"] or ["Shaniwar Wada Pune"]
    ok = all([run(q, download_only) for q in queries])
    sys.exit(0 if ok else 1)
