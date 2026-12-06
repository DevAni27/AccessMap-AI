"""
Table of what is stored for the curated places (database only, no network).

    python scripts/seed_report.py

Shows each place's score, confidence, whether its assessment is complete,
how many findings it rests on and what each evidence source did, so weak
or empty places are visible before the demo.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.database import SessionLocal
from app.services.seeding import DEFAULT_FILE, load_entries, report_rows


def short(status: str) -> str:
    if status.startswith("unavailable"):
        return "FAIL"
    return "empty" if status.startswith("ok:") else "ok"     # "ok: nothing relevant ..." = searched, found nothing


def main() -> int:
    entries = load_entries(DEFAULT_FILE)
    with SessionLocal() as db:
        rows = report_rows(db, entries)

    print(f"{'KEY':15} {'CATEGORY':18} {'SCORE':>6} {'CONF':>6} {'LEVEL':13} {'DONE':5} {'FINDINGS':>8}  OSM/TEXT/IMAGES")
    for r in rows:
        if not r["stored"]:
            print(f"{r['key']:15} {r['category']:18} {'-':>6} {'-':>6} {'not assessed':13}")
            continue
        s = r["sources"]
        sources = "/".join(short(s.get(k, "unavailable")) for k in ("osm", "web_text", "images"))
        print(f"{r['key']:15} {r['category']:18} {r['overall']:6.1f} {r['confidence']:6.1f} {r['level']:13} "
              f"{'yes' if r['complete'] else 'NO':5} {r['observations']:>8}  {sources}")
    done = [r for r in rows if r["stored"]]
    weak = [r for r in done if r["level"] in ("insufficient", "low")]
    print(f"\n{len(done)}/{len(rows)} assessed, {sum(1 for r in done if r['complete'])} complete, "
          f"{len(weak)} with insufficient/low evidence" + (f": {', '.join(r['key'] for r in weak)}" if weak else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
