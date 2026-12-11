"""
Take presentation screenshots of the running app (for slides, a README or
a portfolio). Needs the backend and the frontend running:

    # terminal 1 (backend/):   uvicorn app.main:app
    # terminal 2 (frontend/):  streamlit run app.py
    # terminal 3 (backend/), once:  pip install playwright  &&  python -m playwright install chromium
    python scripts/screenshots.py

Saves sharp (2x) PNGs plus the place's PDF report to ../screenshots/.
Places can be chosen:  --place "Ruby Hall Clinic" --low-place "Lal Mahal" ...
"""

import argparse
import re
import sys
import time
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parents[2] / "screenshots"
HIDE_CHROME = """
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stStatusWidget"],
[data-testid="stDecoration"], .stAppDeployButton { display: none !important; }
"""


def settle(page, extra: float = 1.5) -> None:
    """Wait until Streamlit has finished running the script, then a little more (maps, photos)."""
    page.wait_for_timeout(800)
    for _ in range(120):
        if page.locator("[data-testid='stStatusWidget']").count() == 0 or \
           not page.locator("[data-testid='stStatusWidget']").first.is_visible():
            break
        page.wait_for_timeout(500)
    page.wait_for_timeout(int(extra * 1000))


def shot(page, name: str, height: int = 1400) -> None:
    page.set_viewport_size({"width": 1440, "height": height})
    page.add_style_tag(content=HIDE_CHROME)
    page.wait_for_timeout(700)
    path = OUT / f"{name}.png"
    page.screenshot(path=str(path))
    print(f"  saved {path.name}")


def open_place(page, name: str) -> None:
    page.locator("[data-testid='stSidebar']").get_by_role("button", name=re.compile(re.escape(name))).first.click()
    settle(page, 3)


def tab(page, label: str, wait: float = 2.5) -> None:
    page.get_by_role("tab", name=label).click()
    settle(page, wait)


def scroll_top(page) -> None:
    page.evaluate("""() => { for (const el of document.querySelectorAll('section, div'))
                               if (el.scrollTop) el.scrollTop = 0; window.scrollTo(0, 0); }""")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="http://localhost:8501")
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--place", default="Deenanath Mangeshkar Hospital", help="the main example place")
    ap.add_argument("--photo-place", default="Fergusson College", help="a place whose photos show detections")
    ap.add_argument("--low-place", default="Lal Mahal", help="a low-scoring place, for the recommendations")
    ap.add_argument("--compare", default="Deenanath Mangeshkar Hospital,Ruby Hall Clinic,Jehangir Hospital")
    ap.add_argument("--profile", default="Parent with a stroller", help="profile shown in the last screenshot")
    args = ap.parse_args()

    try:
        places = requests.get(f"{args.api}/places", timeout=20).json()
    except requests.RequestException:
        sys.exit(f"The backend is not running at {args.api} (start it with: uvicorn app.main:app)")
    by_name = {p["name"]: p for p in places}
    for name in [args.place, args.photo_place, args.low_place, *args.compare.split(",")]:
        if name not in by_name:
            sys.exit(f"No stored place called {name!r}. Stored: {', '.join(sorted(by_name))}")

    from playwright.sync_api import sync_playwright
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1400}, device_scale_factor=2)
        page.goto(args.app)
        settle(page, 6)
        print("home")
        shot(page, "01_home", 1500)

        print(args.place)
        open_place(page, args.place)
        shot(page, "02_place_overview", 1500)
        tab(page, "Evidence")
        shot(page, "03_evidence", 1700)
        tab(page, "Guidelines")
        shot(page, "04_guidelines", 1500)
        tab(page, "How it works")
        shot(page, "05_how_it_works", 2000)

        print(args.photo_place)
        open_place(page, args.photo_place)
        tab(page, "Photos", 6)
        shot(page, "06_photos", 1600)

        print(args.low_place)
        open_place(page, args.low_place)
        shot(page, "07_low_score_recommendation", 1100)
        tab(page, "Nearby", 5)
        shot(page, "08_nearby_alternatives", 1700)

        print("compare")
        first, *others = args.compare.split(",")
        open_place(page, first)
        page.get_by_role("button", name=re.compile("Compare with others")).click()
        settle(page, 2)
        for name in others:
            page.locator("[data-testid='stMultiSelect']").first.click()
            page.wait_for_timeout(600)
            page.get_by_role("option", name=name).click()
            page.keyboard.press("Escape")
            settle(page, 2)
        scroll_top(page)
        shot(page, "09_compare", 2300)

        print("profile")
        page.locator("[data-testid='stSidebar'] [data-testid='stSelectbox']").first.click()
        page.wait_for_timeout(600)
        page.get_by_role("option", name=re.compile(re.escape(args.profile))).click()
        settle(page, 2)
        scroll_top(page)
        shot(page, "10_compare_other_profile", 1500)
        browser.close()

    pdf = requests.get(f"{args.api}/locations/{by_name[args.place]['location_id']}/report.pdf", timeout=60)
    if pdf.ok:
        (OUT / "11_report.pdf").write_bytes(pdf.content)
        print("  saved 11_report.pdf")
    print(f"\nDone in {time.time() - t0:.0f} s: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
