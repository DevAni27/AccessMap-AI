"""
Web-search probe: which search engines actually answer our queries?
Needs internet; no database, no model. About 3-4 minutes.

    python scripts/search_probe.py

The `ddgs` library is not an official search API: it reads the result pages
of several public search engines (DuckDuckGo, Brave, Mojeek, Yahoo,
Startpage, plus Wikipedia/Grokipedia). Engines that notice automated
queries answer with nothing, and the library then raises
"DDGSException: No results found."

This probe sends the SAME 10 real queries (5 benchmark places x 2 wordings)
to each engine on its own, to Serper (if SERPER_API_KEY is set in .env),
and through the app's search module (app/search.py: Serper first, ddgs as
fallback, disk cache). Per configuration it reports:
    OK        queries that returned any result
    FAILED    queries that raised (blocked, timed out, nothing found)
    RESULTS   average results per working query
    RELEVANT  results our relevance filter would keep (about the place,
              in Pune, mentioning accessibility): the number that matters
    SECONDS   average time per query
Nothing is changed in the app; the numbers decide how to configure search.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ddgs import DDGS

from app.agents.web_evidence import QUERY_TEMPLATES, _is_relevant, ddgs_throttle
from app.search import _serper, _serper_key, provider_in_use, search_text

PLACES = ["Ruby Hall Clinic", "Phoenix Marketcity", "Fergusson College", "Aga Khan Palace", "Vaishali"]
TEMPLATES = QUERY_TEMPLATES[:2]
CONFIGS = [
    ("today: auto, us-en", "auto", "us-en"),
    ("auto, in-en", "auto", "in-en"),
    ("duckduckgo, in-en", "duckduckgo", "in-en"),
    ("brave, in-en", "brave", "in-en"),
    ("mojeek, in-en", "mojeek", "in-en"),
    ("yahoo, in-en", "yahoo", "in-en"),
    ("startpage, in-en", "startpage", "in-en"),
]


def run_ddgs(backend: str, region: str):
    def call(query):
        ddgs_throttle.wait()
        return DDGS().text(query, region=region, backend=backend, max_results=10) or []
    return call


def main() -> int:
    queries = [(name, t.format(name=name)) for name in PLACES for t in TEMPLATES]
    configs = [(label, run_ddgs(backend, region)) for label, backend, region in CONFIGS]
    key = _serper_key()
    if key:
        configs.append(("serper (Google, India)", lambda q: _serper("text", q, 10, key)))
    else:
        print("No SERPER_API_KEY in .env: the Serper row is skipped.")
    configs.append(("app search (cached)", lambda q: search_text(q, 10).results))
    print(f"App search provider: {provider_in_use()}")
    print(f"{len(queries)} queries per configuration, e.g. {queries[0][1]!r}\n")
    print(f"{'CONFIGURATION':22} {'OK':>4} {'FAILED':>6} {'RESULTS':>7} {'RELEVANT':>8} {'SECONDS':>7}  LAST ERROR")
    for label, call in configs:
        ok = failed = results = relevant = 0
        seconds = 0.0
        last_error = ""
        for name, query in queries:
            start = time.monotonic()
            try:
                found = call(query)
                ok += 1
                results += len(found)
                relevant += sum(_is_relevant(r, [name]) for r in found)
            except Exception as e:
                failed += 1
                last_error = f"{type(e).__name__}: {str(e)[:60]}"
            seconds += time.monotonic() - start
        avg = results / ok if ok else 0
        print(f"{label:22} {ok:>4} {failed:>6} {avg:>7.1f} {relevant:>8} {seconds / len(queries):>7.1f}  {last_error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
