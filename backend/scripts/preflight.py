"""
Check (and pin) the 20 curated demo places BEFORE seeding. Needs internet
only: no database, no Gemini. ~1 s per place.

    python scripts/preflight.py                    check all entries, change nothing
    python scripts/preflight.py --pin              also write osm_ref into data/pune_locations.json
                                                   for every entry that passed and is not pinned yet
    python scripts/preflight.py --only ruby_hall,phoenix
    python scripts/preflight.py --file other.json

For each entry it finds the OpenStreetMap object (by its pinned id, or by
search) and checks that it is the right kind of object and has a matching
name. Entries marked CHECK are never pinned: look at the candidates with
    python scripts/debug_resolution.py "<the entry's query>"
then fix the entry's "query" in the JSON, or set its "osm_ref" by hand.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.seeding import DEFAULT_FILE, SeedError, load_entries, resolve_entry, save_pins


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default=str(DEFAULT_FILE))
    parser.add_argument("--only", help="comma-separated entry keys")
    parser.add_argument("--pin", action="store_true", help="write osm_ref for entries that passed")
    args = parser.parse_args()

    entries = load_entries(args.file)
    if args.only:
        wanted = set(args.only.split(","))
        unknown = wanted - {e.key for e in entries}
        if unknown:
            sys.exit(f"Unknown keys: {sorted(unknown)}")
        entries = [e for e in entries if e.key in wanted]

    to_pin: dict[str, str] = {}
    counts = {"OK": 0, "CHECK": 0, "ERROR": 0}
    print(f"{'#':>5} {'KEY':15} {'VERDICT':7} {'OSM REF':13} {'OSM TYPE':22} OSM NAME")
    for i, entry in enumerate(entries, 1):
        try:
            resolved = resolve_entry(entry)
        except Exception as e:
            counts["ERROR"] += 1
            print(f"{i:>5} {entry.key:15} {'ERROR':7} {'-':13} {'-':22} {type(e).__name__}: {e}")
            continue
        verdict = "OK" if resolved.ok else "CHECK"
        counts[verdict] += 1
        ref = resolved.location.osm_ref or "-"
        pinned = "  (pinned)" if resolved.pinned else ""
        print(f"{i:>5} {entry.key:15} {verdict:7} {ref:13} {resolved.osm_label:22} {resolved.osm_name}{pinned}")
        for problem in resolved.problems:
            print(f"{'':>6}- {problem}")
        if resolved.ok and not resolved.pinned and resolved.location.osm_ref:
            to_pin[entry.key] = resolved.location.osm_ref

    print(f"\n{counts['OK']} ok, {counts['CHECK']} need a look, {counts['ERROR']} errors")
    if args.pin:
        if to_pin:
            save_pins(to_pin, args.file)
            print(f"Pinned {len(to_pin)} entr{'y' if len(to_pin) == 1 else 'ies'}: {', '.join(to_pin)}")
        else:
            print("Nothing new to pin.")
    elif to_pin:
        print(f"{len(to_pin)} entries are ready to pin: re-run with --pin to save their osm_ref.")
    return 0 if counts["CHECK"] == counts["ERROR"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
