"""
See what the text model finds for each benchmark place (Step 2 gate).
No database, no internet: reads the evidence already collected by
scripts/evidence_report.py (latest run in data/evidence_runs/) and runs the
real Text Analysis agent (OSM rules + the trained text model) on it.

    python scripts/try_text_model.py                      # all 20 places
    python scripts/try_text_model.py --only ruby_hall,lal_mahal
    python scripts/try_text_model.py --run data/evidence_runs/20261207-1405
    python scripts/try_text_model.py --all-quotes         # every supporting sentence, not just the best

For every place: how many sentences were read, then each feature found,
with the model's confidence, the sentence it comes from and its source.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents.contracts import EvidenceSentence, OSMTag, TextAnalysisInput
from app.agents.text_analysis import analyze_text, get_reader
from app.features import FEATURES

RUNS = Path(__file__).resolve().parents[1] / "data" / "evidence_runs"


def latest_run() -> Path | None:
    runs = sorted(d for d in RUNS.iterdir() if d.is_dir() and d.name.count("-") == 1) if RUNS.exists() else []
    return runs[-1] if runs else None


def input_from_dump(dump: dict) -> TextAnalysisInput:
    """The same text the live pipeline gives the agent: snippets, result-page
    sentences and official-website sentences."""
    ev = dump.get("evidence") or {}
    sentences = [EvidenceSentence(text=e["text"], source="result page", url=e.get("url", ""),
                                  context=e.get("heading", ""))
                 for e in (dump.get("result_pages") or {}).get("excerpts", [])]
    sentences += [EvidenceSentence(text=s["text"], source="official website", url=s.get("url", ""))
                  for s in (dump.get("official_website") or {}).get("sentences", [])]
    return TextAnalysisInput(location_id=f"bench_{dump['key']}", location_name=dump["name"],
                             category=dump.get("category", ""),
                             osm_tags=[OSMTag.model_validate(t) for t in ev.get("osm_tags", [])],
                             text_snippets=ev.get("text_snippets", []), sentences=sentences)


def where(url: str | None) -> str:
    return urlsplit(url).netloc.removeprefix("www.") if url else "search snippet"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="evidence run folder (default: the latest benchmark run)")
    ap.add_argument("--only", help="comma-separated place keys")
    ap.add_argument("--all-quotes", action="store_true")
    args = ap.parse_args()

    run = Path(args.run) if args.run else latest_run()
    if not run or not run.exists():
        sys.exit("No evidence run found: run scripts/evidence_report.py first.")
    dumps = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(run.glob("*.json"))]
    if args.only:
        keep = set(args.only.split(","))
        dumps = [d for d in dumps if d["key"] in keep]

    t0 = time.time()
    reader = get_reader()
    print(f"evidence: {run.name}   reader: {getattr(reader, 'name', type(reader).__name__)} "
          f"(loaded in {time.time() - t0:.0f} s)")
    if getattr(reader, "fallback_reason", ""):
        print("WARNING:", reader.fallback_reason)

    places_with_text_findings = 0
    total_sentences = 0
    t1 = time.time()
    for dump in dumps:
        out = analyze_text(input_from_dump(dump))
        total_sentences += out.sentences_read
        text_obs = [o for o in out.observations if o.source == "text"]
        places_with_text_findings += bool(text_obs)
        print(f"\n{dump['name']}  ({dump.get('category', '')}) - read {out.sentences_read} sentences")
        if not out.observations:
            print("   nothing found: every feature stays 'not verified'")
        shown: set[tuple[str, str, str]] = set()
        for o in out.observations:
            claim = (o.feature, o.status, o.source)
            if claim in shown and not args.all_quotes:
                continue
            shown.add(claim)
            label = FEATURES[o.feature].label
            mark = "YES" if o.status == "detected" else "NO "
            if o.source == "osm":
                print(f"   {mark} {label:32} {o.confidence:4.2f}  OSM tag {o.evidence}")
            else:
                quote = o.evidence if len(o.evidence) <= 150 else o.evidence[:147] + "..."
                print(f"   {mark} {label:32} {o.confidence:4.2f}  \"{quote}\"  [{where(o.source_url)}]")

    secs = time.time() - t1
    print(f"\n{places_with_text_findings}/{len(dumps)} places with findings from web text; "
          f"{total_sentences} sentences read in {secs:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
