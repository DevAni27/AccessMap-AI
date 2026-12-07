"""
Full pages behind the search results (Step 1c, part 2).

The first benchmark run showed where accessibility facts about Pune places
actually are: visitor guides ("Ramps at main entry points, accessible
restrooms"), news ("a ramp ... once inside, there are no lifts"), Q&A pages
("Lal Mahal is not wheelchair accessible") and listing pages. The search
only gives us a two-line snippet of each; this module reads the page.

    read_pages(urls, names) -> PageEvidence: excerpts, each with its page
                               URL and the heading it appeared under

Rules:
  * Sites whose terms forbid automated access (Justdial, Zomato,
    Tripadvisor, Google, social networks, ...) are never fetched: their
    search snippet is all we use. Every other site's robots.txt is respected.
  * Only text about THIS place is kept: a sentence that names it, a sentence
    under a heading that names it (guides covering many places), or any
    sentence of a page whose title / main heading names it.
  * Nothing is judged here; `mentions_access` only flags accessibility words
    for the coverage report. The text classifier decides later.

No database access, no LLM.
"""

import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit, urlunsplit

from bs4 import BeautifulSoup

from app.agents.web_evidence import GENERIC_NAME_WORDS
from app.agents.website_evidence import (
    ACCESS_WORDS, MAX_SENTENCE_CHARS, MIN_SENTENCE_CHARS, ROBOTS_AGENT, _SENTENCE_END, _get_html, _robots, site_key,
)

MAX_PAGES = 6
MAX_EXCERPTS_PER_PAGE = 40

# Terms of service forbid automated access: snippet only, never the page.
SNIPPET_ONLY = {
    "justdial.com", "zomato.com", "swiggy.com", "magicpin.in", "eazydiner.com", "dineout.co.in",
    "tripadvisor.com", "tripadvisor.in", "practo.com", "lybrate.com", "google.com", "google.co.in",
    "facebook.com", "instagram.com", "x.com", "twitter.com", "linkedin.com", "youtube.com",
    "booking.com", "makemytrip.com", "goibibo.com", "agoda.com", "airbnb.com", "airbnb.co.in",
    "quora.com", "reddit.com", "amazon.in", "amazon.com", "yelp.com",
}
BLOCK_TAGS = ["h1", "h2", "h3", "h4", "p", "li", "td", "dd", "dt", "blockquote", "figcaption"]
HEADING_TAGS = {"h1", "h2", "h3", "h4"}
NOISE_TAGS = ["script", "style", "noscript", "svg", "iframe", "form", "nav", "footer", "header", "aside"]


@dataclass
class Excerpt:
    text: str
    url: str
    heading: str
    mentions_access: bool


@dataclass
class PageEvidence:
    pages_read: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)       # "url: reason"
    excerpts: list[Excerpt] = field(default_factory=list)
    status: str = ""

    def to_dict(self) -> dict:
        return {"status": self.status, "pages_read": self.pages_read, "skipped": self.skipped,
                "excerpts": [e.__dict__ for e in self.excerpts]}


def is_snippet_only(url: str) -> bool:
    host = site_key(url)
    return any(host == d or host.endswith("." + d) for d in SNIPPET_ONLY)


def names_place(text: str, names: list[str]) -> bool:
    """Does `text` name the place? At least two distinctive words of one of
    its names (one if the name has only one), as whole words."""
    words_in_text = set(re.findall(r"[a-z0-9]+", text.lower()))
    for name in names:
        distinctive = [w for w in re.findall(r"[a-z0-9]+", name.lower())
                       if len(w) > 3 and w not in GENERIC_NAME_WORDS]
        if distinctive and sum(w in words_in_text for w in distinctive) >= min(2, len(distinctive)):
            return True
    return False


def _blocks(soup: BeautifulSoup):
    """(tag name, text) of the innermost text blocks, in document order."""
    for el in soup.find_all(BLOCK_TAGS):
        if el.name not in HEADING_TAGS and el.find(BLOCK_TAGS):
            # its inner blocks are visited themselves; keep only its own loose text
            text = " ".join(" ".join(el.find_all(string=True, recursive=False)).split())
        else:
            text = " ".join(el.get_text(" ").split())
        if text:
            yield el.name, text


def excerpts_from(html: str, url: str, names: list[str]) -> list[Excerpt]:
    soup = BeautifulSoup(html, "html.parser")
    title = " ".join((soup.title.get_text(" ") if soup.title else "").split())
    for tag in soup(NOISE_TAGS):
        tag.decompose()
    h1 = soup.find("h1")
    whole_page = names_place(title, names) or (h1 is not None and names_place(h1.get_text(" "), names))

    kept: list[Excerpt] = []
    seen: set[str] = set()
    heading = title
    for tag, text in _blocks(soup):
        if tag in HEADING_TAGS:
            heading = text[:150]
            continue
        heading_names_it = names_place(heading, names)
        for sentence in _SENTENCE_END.split(text):
            sentence = sentence.strip()
            if not MIN_SENTENCE_CHARS <= len(sentence) <= MAX_SENTENCE_CHARS or sentence.casefold() in seen:
                continue
            if whole_page or heading_names_it or names_place(sentence, names):
                seen.add(sentence.casefold())
                kept.append(Excerpt(text=sentence, url=url, heading=heading,
                                    mentions_access=bool(ACCESS_WORDS.search(sentence))))
    # keep the accessibility sentences first if a page has too many
    kept.sort(key=lambda e: not e.mentions_access)
    return kept[:MAX_EXCERPTS_PER_PAGE]


def read_pages(urls: list[str], names: list[str], fetch=_get_html, robots=_robots) -> PageEvidence:
    ev = PageEvidence()
    rules_by_site: dict[str, object] = {}
    failures = 0
    for url in urls[:MAX_PAGES]:
        if is_snippet_only(url):
            ev.skipped.append(f"{url}: snippet only (site terms forbid automated access)")
            continue
        site = site_key(url)
        if site not in rules_by_site:
            parts = urlsplit(url)
            rules_by_site[site] = robots(urlunsplit((parts.scheme, parts.netloc, "/", "", "")))
        rules = rules_by_site[site]
        if rules is not None and not rules.can_fetch(ROBOTS_AGENT, url):
            ev.skipped.append(f"{url}: robots.txt")
            continue
        try:
            final_url, html = fetch(url)
        except ValueError as e:
            failures += 1
            ev.skipped.append(f"{url}: {e}")
            continue
        ev.pages_read.append(final_url)
        ev.excerpts.extend(excerpts_from(html, final_url, names))

    if not urls:
        ev.status = "ok: no relevant result pages to read"
    elif ev.pages_read:
        access = sum(e.mentions_access for e in ev.excerpts)
        ev.status = (f"ok ({len(ev.pages_read)} of {min(len(urls), MAX_PAGES)} pages read, "
                     f"{len(ev.excerpts)} sentences about the place, {access} mention accessibility)")
    elif failures:
        ev.status = f"unavailable: none of the pages loaded ({failures} failed)"
    else:
        ev.status = "ok: no page could be read (snippet-only sites or robots.txt)"
    return ev
