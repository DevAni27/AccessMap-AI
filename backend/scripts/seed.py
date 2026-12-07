"""
Seed the curated demo places: store each one, collect its evidence, assess
it and save the assessment. Needs the database and internet (Gemini only
for the photo and guideline agents until Steps 3-4 replace it).

    python scripts/seed.py --only ruby_hall,phoenix     try two places first
    python scripts/seed.py                              all 20 (~10-15 min)
    python scripts/seed.py --limit 5
    python scripts/seed.py --refresh                    collect fresh evidence and re-assess

Resumable: places that already have a complete assessment are served from
cache (instant), and places whose last run was incomplete (a search or
Gemini failure) are retried. Just run it again. One place failing never
stops the others. Entries must be pinned first: scripts/preflight.py --pin.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.database import SessionLocal
from app.services.seeding import DEFAULT_FILE, load_entries, seed_all


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default=str(DEFAULT_FILE))
    parser.add_argument("--only", help="comma-separated entry keys")
    parser.add_argument("--limit", type=int, help="seed only the first N entries")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--allow-unpinned", action="store_true",
                        help="also seed entries without osm_ref (they must still pass the checks)")
    args = parser.parse_args()

    entries = load_entries(args.file)
    if args.only:
        wanted = set(args.only.split(","))
        unknown = wanted - {e.key for e in entries}
        if unknown:
            sys.exit(f"Unknown keys: {sorted(unknown)}")
        entries = [e for e in entries if e.key in wanted]
    if args.limit:
        entries = entries[: args.limit]

    results = seed_all(entries, SessionLocal, refresh=args.refresh, allow_unpinned=args.allow_unpinned)

    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    print("\n" + ", ".join(f"{n} {status}" for status, n in sorted(counts.items())))
    if counts.get("incomplete") or counts.get("failed"):
        print("Run the same command again to retry the incomplete / failed ones.")
    if counts.get("unpinned"):
        print("Some entries are not pinned: run python scripts/preflight.py --pin")
    print("See the table with: python scripts/seed_report.py")
    return 0 if set(counts) <= {"done"} else 1


if __name__ == "__main__":
    sys.exit(main())
