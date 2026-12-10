"""
AccessMap AI — demo frontend (Streamlit).

A thin client: every number on screen comes from the FastAPI backend.

    # terminal 1 (backend/):   uvicorn app.main:app
    # terminal 2 (frontend/):  streamlit run app.py

Set ACCESSMAP_API if the backend is not on http://localhost:8000.
"""

import html
import io
import os
import re
from urllib.parse import urlsplit

import pydeck as pdk
import requests
import streamlit as st

API = os.environ.get("ACCESSMAP_API", "http://localhost:8000").rstrip("/")
ASSESS_TIMEOUT = 600      # a new place: evidence + models (+ discovery of alternatives when it scores low)
UA = "AccessMapAI/0.1 (https://github.com/DevAni27/AccessMap-AI; college project)"

FEATURE_ORDER = [
    "accessible_entrance", "stairs", "ramp", "lift_or_elevator_sign", "handrail",
    "accessible_toilet_sign", "accessible_parking_sign", "pathway_obstruction",
    "accessible_internal_movement", "accessible_seating",
]
SOURCE_NAMES = {"osm": "OpenStreetMap", "text": "Web text", "image": "Photos", "user": "Visitors"}
CATEGORY_ICONS = {"hospital": "🏥", "mall": "🛍️", "restaurant": "🍽️", "college": "🎓", "tourist_attraction": "🏛️"}

st.set_page_config(page_title="AccessMap AI", page_icon="♿", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
  --brand: #0f766e; --brand-2: #14b8a6; --ink: #0f172a; --muted: #64748b; --line: #e2e8f0;
  --bg: #f8fafc; --card: #ffffff; --good: #16a34a; --mid: #d97706; --bad: #dc2626; --none: #94a3b8;
}
html, body, [class*="css"], .stMarkdown, .stButton button { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.2rem; max-width: 1180px; }
h1, h2, h3 { color: var(--ink); letter-spacing: -0.02em; }
.muted { color: var(--muted); font-size: 0.9rem; }

.hero { background: linear-gradient(135deg, #0f766e 0%, #0e7490 55%, #1e40af 100%); color: white;
        border-radius: 18px; padding: 26px 30px 20px; margin-bottom: 14px; }
.hero h1 { color: white; margin: 0; font-size: 2.1rem; font-weight: 800; }
.hero p { color: #ccfbf1; margin: 6px 0 0; font-size: 1.02rem; }

.card { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 18px 20px;
        box-shadow: 0 1px 2px rgba(15,23,42,.04); margin-bottom: 12px; }
.chip { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .78rem; font-weight: 600;
        margin: 2px 4px 2px 0; border: 1px solid transparent; }
.chip.good { background: #dcfce7; color: #166534; } .chip.bad { background: #fee2e2; color: #991b1b; }
.chip.mid { background: #fef3c7; color: #92400e; } .chip.none { background: #f1f5f9; color: #475569; }
.chip.brand { background: #ccfbf1; color: #115e59; } .chip.outline { border-color: var(--line); color: var(--muted); }

.stat { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 12px 14px; }
.stat .v { font-size: 1.5rem; font-weight: 700; color: var(--ink); line-height: 1.1; }
.stat .l { font-size: .78rem; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }

.bar-row { display: grid; grid-template-columns: 210px 1fr 48px; align-items: center; gap: 12px; margin: 9px 0; }
.bar-label { font-size: .92rem; color: var(--ink); }
.bar-label small { color: var(--muted); display: block; font-size: .75rem; }
.bar { height: 12px; background: #f1f5f9; border-radius: 999px; overflow: hidden; }
.bar > div { height: 100%; border-radius: 999px; }
.bar-val { font-weight: 700; text-align: right; color: var(--ink); }

.feature { border-left: 4px solid var(--none); }
.feature.good { border-left-color: var(--good); } .feature.bad { border-left-color: var(--bad); }
.feature.mid { border-left-color: var(--mid); }
.ev { font-size: .88rem; color: #334155; margin: 6px 0 0 2px; }
.ev a { color: var(--brand); text-decoration: none; font-weight: 500; }
.quote { color: #334155; font-style: italic; }

.flow { display: flex; flex-wrap: wrap; gap: 8px; align-items: stretch; }
.flow .step { flex: 1 1 150px; background: var(--card); border: 1px solid var(--line); border-radius: 12px;
              padding: 10px 12px; font-size: .84rem; }
.flow .step b { display: block; color: var(--brand); margin-bottom: 3px; }

.cmp { width: 100%; border-collapse: collapse; font-size: .9rem; table-layout: fixed; }
.cmp th:first-child { width: 30%; }
.cmp th, .cmp td { padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: center; }
.cmp th:first-child, .cmp td:first-child { text-align: left; color: var(--ink); }
.cmp thead th { background: #f1f5f9; font-weight: 700; }
.cmp td.best { background: #ecfdf5; font-weight: 700; }
.cmp .mini { height: 8px; background: #f1f5f9; border-radius: 999px; overflow: hidden; margin-top: 4px; }
.cmp .mini > div { height: 100%; border-radius: 999px; }

section[data-testid="stSidebar"] .stButton button { justify-content: flex-start; text-align: left;
        border-radius: 10px; font-size: .88rem; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
</style>""", unsafe_allow_html=True)


# ── backend calls ───────────────────────────────────────────────────────
class BackendError(RuntimeError):
    pass


def call(method: str, path: str, timeout: float = 30, **kw):
    try:
        r = requests.request(method, f"{API}{path}", timeout=timeout, **kw)
    except requests.ConnectionError:
        raise BackendError(f"Cannot reach the backend at {API}. Start it in backend/ with: uvicorn app.main:app")
    except requests.Timeout:
        raise BackendError("The backend took too long to answer. Try again; finished steps are cached.")
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text[:200]
        raise BackendError(f"{detail} (HTTP {r.status_code})")
    return r.json()


@st.cache_data(ttl=30, show_spinner=False)
def places(_refresh_token: int):
    return call("GET", "/places")


@st.cache_data(ttl=300, show_spinner=False)
def model_facts():
    try:
        return call("GET", "/about/models")
    except BackendError:
        return {}


@st.cache_data(ttl=300, show_spinner=False)
def profile_list():
    try:
        return call("GET", "/profiles")
    except BackendError:
        return [{"key": "wheelchair", "label": "Wheelchair user", "description": "", "weights": {}, "default": True}]


def latest_assessment(location_id: str):
    try:
        return call("GET", f"/locations/{location_id}/assessment")
    except BackendError as e:
        if "No assessment yet" in str(e):
            return None
        raise


_COMMONS = re.compile(r"^https://upload\.wikimedia\.org/wikipedia/commons/([0-9a-f])/([0-9a-f]{2})/([^/?#]+)$")


def thumb(url: str, width: int = 960) -> str:
    url = url.split("?", 1)[0].split("#", 1)[0]          # Commons appends ?utm_source=... tracking
    m = _COMMONS.match(url)
    if not m:
        return url
    a, ab, name = m.groups()
    return f"https://upload.wikimedia.org/wikipedia/commons/thumb/{a}/{ab}/{name}/{width}px-{name}"


@st.cache_data(ttl=3600, show_spinner=False)
def photo_bytes(url: str) -> bytes | None:
    try:
        r = requests.get(thumb(url), timeout=20, headers={"User-Agent": UA})
        r.raise_for_status()
        return r.content
    except requests.RequestException:
        return None


# ── small helpers ───────────────────────────────────────────────────────
def esc(text) -> str:
    return html.escape(str(text or ""))


def band(score: float | None, level: str | None = None) -> str:
    if score is None or level == "insufficient":
        return "none"
    return "good" if score >= 65 else "mid" if score >= 55 else "bad"


BAND_COLOUR = {"good": "#16a34a", "mid": "#d97706", "bad": "#dc2626", "none": "#94a3b8"}


def gauge(score: float, level: str, confidence: float) -> str:
    """An SVG ring: the score, coloured by band; grey when evidence is insufficient."""
    b = band(score, level)
    colour = BAND_COLOUR[b]
    r, c = 54, 2 * 3.14159 * 54
    filled = c * max(0.0, min(score, 100.0)) / 100
    label = "—" if b == "none" else f"{score:.0f}"
    return f"""
<div style="display:flex;flex-direction:column;align-items:center">
<svg width="150" height="150" viewBox="0 0 140 140">
  <circle cx="70" cy="70" r="{r}" fill="none" stroke="#eef2f7" stroke-width="14"/>
  <circle cx="70" cy="70" r="{r}" fill="none" stroke="{colour}" stroke-width="14" stroke-linecap="round"
          stroke-dasharray="{filled:.1f} {c:.1f}" transform="rotate(-90 70 70)"/>
  <text x="70" y="70" text-anchor="middle" font-family="Inter" font-size="38" font-weight="800" fill="#0f172a">{label}</text>
  <text x="70" y="94" text-anchor="middle" font-family="Inter" font-size="12" fill="#64748b">out of 100</text>
</svg>
<div class="muted">confidence {confidence:.0f}%</div></div>"""


PROFILE_ICONS = {"wheelchair": "♿", "walker": "🧓", "stroller": "👶"}


def for_profile(entity: dict, profile: str | None = None) -> tuple[float | None, float | None, str]:
    """(score, confidence, evidence level) of a scoring dict or place summary for a profile."""
    profile = profile or st.session_state.get("profile", "wheelchair")
    for p in entity.get("profiles") or []:
        if p["profile"] == profile:
            return p["score"], p["confidence"], p["evidence_level"]
    return entity.get("overall_score"), entity.get("confidence_score"), entity.get("evidence_level") or "insufficient"


def profile_value(p: dict) -> str:
    return "—" if p["evidence_level"] == "insufficient" else f"{p['score']:.0f}"


def score_text(entity: dict) -> str:
    score, _, level = for_profile(entity)
    return "—" if score is None or level == "insufficient" else f"{score:.0f}"


def chip(text: str, kind: str = "none") -> str:
    return f"<span class='chip {kind}'>{esc(text)}</span>"


# ── state ───────────────────────────────────────────────────────────────
ss = st.session_state
ss.setdefault("location_id", None)
ss.setdefault("report", None)
ss.setdefault("places_token", 0)
ss.setdefault("profile", "wheelchair")
ss.setdefault("page", "place")          # "place" | "compare"
ss.setdefault("compare", [])            # location ids picked for the compare view


def select(location_id: str | None):
    ss.location_id = location_id
    ss.report = None
    ss.page = "place"


def open_compare(ids: list[str], replace: bool = False):
    """Go to the compare page with these places added (at most 3, newest kept)."""
    chosen = [] if replace else [i for i in ss.compare if i not in ids]
    ss.compare = (chosen + ids)[-3:]
    ss.compare_dirty = True
    ss.page = "compare"
    st.rerun()


def assess(query: str, refresh: bool = False):
    with st.spinner("Finding the place, reading map data, web pages and photos, running the models… "
                    "(up to 2 minutes for a new place)"):
        try:
            report = call("POST", "/assess", timeout=ASSESS_TIMEOUT, json={"query": query.strip(), "refresh": refresh})
        except BackendError as e:
            st.error(str(e))
            return
    ss.location_id = report["location"]["location_id"]
    ss.report = report
    ss.places_token += 1
    st.rerun()


# ── sidebar: stored places ──────────────────────────────────────────────
try:
    all_places = places(ss.places_token)
except BackendError as e:
    st.error(str(e))
    st.stop()
assessed = [p for p in all_places if p["overall_score"] is not None]
PROFILES = {p["key"]: p for p in profile_list()}
if ss.profile not in PROFILES:
    ss.profile = next(iter(PROFILES))

with st.sidebar:
    st.markdown("### ♿ AccessMap AI")
    st.selectbox("Score for", list(PROFILES), key="profile",
                 format_func=lambda k: f"{PROFILE_ICONS.get(k, '•')} {PROFILES[k]['label']}",
                 help="Personal accessibility profile: the same evidence, weighted for what matters to you.")
    if PROFILES[ss.profile].get("description"):
        st.caption(PROFILES[ss.profile]["description"])
    assessed.sort(key=lambda p: (-(for_profile(p)[0] or 0), p["name"].lower()))
    n1, n2 = st.columns(2)
    if n1.button("← Home", use_container_width=True):
        select(None)
        st.rerun()
    if n2.button("⚖ Compare", use_container_width=True, type="primary" if ss.page == "compare" else "secondary"):
        open_compare([ss.location_id] if ss.location_id else [])
    categories = sorted({p["category"] for p in assessed})
    chosen = st.selectbox("Assessed places", ["All categories"] + categories,
                          format_func=lambda c: c if c == "All categories" else
                          f"{CATEGORY_ICONS.get(c, '📍')} {c.replace('_', ' ').title()}")
    for p in assessed:
        if chosen != "All categories" and p["category"] != chosen:
            continue
        value, _, level = for_profile(p)
        score = score_text(p)
        dot = {"good": "🟢", "mid": "🟠", "bad": "🔴", "none": "⚪"}[band(value, level)]
        if st.button(f"{dot} {score} · {p['name']}", key=f"pick_{p['location_id']}", use_container_width=True,
                     type="primary" if p["location_id"] == ss.location_id and ss.page == "place" else "secondary",
                     help=f"{p['category'].replace('_', ' ')} · {level} evidence"):
            select(p["location_id"])
            st.rerun()


# ── header + search (every page) ───────────────────────────────────────
if ss.location_id is None and ss.page != "compare":
    st.markdown("""<div class="hero"><h1>♿ AccessMap AI</h1>
<p>Evidence-based accessibility for places in Pune — for wheelchair users, elderly visitors and parents with
strollers: map data, web text and photos read by our own models, checked against India's national accessibility
guidelines, with more accessible places nearby.</p></div>""",
                unsafe_allow_html=True)
else:                                   # compact header on a place's page
    st.markdown("""<div class="hero" style="padding:12px 22px"><h1 style="font-size:1.35rem">♿ AccessMap AI</h1></div>""",
                unsafe_allow_html=True)
with st.form("search", border=False):
    c1, c2, c3 = st.columns([6, 1.3, 1.2])
    query = c1.text_input("Place", placeholder="Search any place in Pune, e.g. Ruby Hall Clinic",
                          label_visibility="collapsed")
    refresh = c2.checkbox("Fresh evidence", help="Ignore the stored assessment and collect everything again (slower).")
    go = c3.form_submit_button("Assess", type="primary", use_container_width=True)
if go and query.strip():
    assess(query, refresh)


# ── home page ───────────────────────────────────────────────────────────
def home():
    a, b, c = st.columns(3)
    for col, (title, text) in zip((a, b, c), [
        ("1 · Evidence", "OpenStreetMap tags, Google results, the pages behind them, the official website and "
                         "photos of the place from Commons, the website and image search."),
        ("2 · Our models", "A fine-tuned DeBERTa text model reads every sentence; YOLOv8 + CLIP look at the photos. "
                           "No LLM anywhere."),
        ("3 · Guidelines & alternatives", "Every finding is tied to a clause of the Harmonised Guidelines 2021, "
                                          "and nearby places are discovered and compared."),
    ]):
        col.markdown(f"<div class='card'><b>{title}</b><div class='muted' style='margin-top:6px'>{text}</div></div>",
                     unsafe_allow_html=True)

    if not assessed:
        st.info("No places assessed yet: search for one above.")
        return
    st.markdown("#### Assessed places")
    points = [{"name": p["name"], "lat": p["latitude"], "lon": p["longitude"],
               "score": score_text(p),
               "colour": [int(BAND_COLOUR[band(for_profile(p)[0], for_profile(p)[2])][i:i + 2], 16)
                          for i in (1, 3, 5)]} for p in assessed]
    layer = pdk.Layer("ScatterplotLayer", data=points, get_position="[lon, lat]", get_fill_color="colour",
                      get_radius=180, radius_min_pixels=6, pickable=True, opacity=0.85)
    centre = (sum(p["lat"] for p in points) / len(points), sum(p["lon"] for p in points) / len(points))
    st.pydeck_chart(pdk.Deck(layers=[layer], map_provider="carto", map_style="light",
                             initial_view_state=pdk.ViewState(latitude=centre[0], longitude=centre[1], zoom=11.3),
                             tooltip={"text": "{name}\nscore {score}"}), height=380)
    st.caption("🟢 65+  ·  🟠 55–65  ·  🔴 below 55  ·  ⚪ not enough evidence for a score")

    best = [p for p in assessed if p.get("evidence_level") not in (None, "insufficient")][:6]
    if best:
        st.markdown(f"#### Best documented — for {PROFILES[ss.profile]['label'].lower()}")
        cols = st.columns(3)
        for i, p in enumerate(best):
            with cols[i % 3]:
                st.markdown(f"<div class='card'><div class='muted'>{CATEGORY_ICONS.get(p['category'], '📍')} "
                            f"{esc(p['category'].replace('_', ' '))}</div><b>{esc(p['name'])}</b>"
                            f"<div style='font-size:1.6rem;font-weight:800;color:{BAND_COLOUR[band(for_profile(p)[0])]}'>"
                            f"{for_profile(p)[0]:.0f}</div><div class='muted'>{esc(p['evidence_level'])} evidence"
                            f"</div></div>", unsafe_allow_html=True)
                if st.button("Open", key=f"home_{p['location_id']}", use_container_width=True):
                    select(p["location_id"])
                    st.rerun()


# ── place page ──────────────────────────────────────────────────────────
def header(report):
    s, loc, ev = report["scoring"], report["location"], report["evidence"]
    level = s["evidence_level"]
    left, right = st.columns([3, 1.1])
    with left:
        icon = CATEGORY_ICONS.get(loc["category"], "📍")
        st.markdown(f"<h2 style='margin-bottom:2px'>{esc(loc['name'])}</h2>"
                    f"<div class='muted'>{esc(loc.get('address') or '')}</div>", unsafe_allow_html=True)
        lvl_kind = {"high": "good", "moderate": "brand", "low": "mid", "insufficient": "none"}.get(level, "none")
        st.markdown(chip(f"{icon} {loc['category'].replace('_', ' ')}", "outline")
                    + chip(f"{level} evidence", lvl_kind)
                    + (chip("from cache", "outline") if report.get("cached") else ""), unsafe_allow_html=True)
        present = [f["label"] for f in s["features"] if f["polarity"] == "benefit" and f["status"] == "detected"]
        barriers = [f["label"] for f in s["features"] if f["polarity"] == "barrier" and f["status"] == "detected"]
        absent = [f["label"] for f in s["features"] if f["polarity"] == "benefit" and f["status"] == "not_detected"]
        unsure = [f["label"] for f in s["features"] if f["status"] == "uncertain"]
        rows = []
        if present:
            rows.append("<b>Found</b> " + "".join(chip(x, "good") for x in present))
        if barriers:
            rows.append("<b>Barriers</b> " + "".join(chip(x, "bad") for x in barriers))
        if absent:
            rows.append("<b>Missing</b> " + "".join(chip(x, "bad") for x in absent))
        if unsure:
            rows.append("<b>Conflicting</b> " + "".join(chip(x, "mid") for x in unsure))
        if rows:
            st.markdown("<div style='margin-top:10px'>" + "<br>".join(rows) + "</div>", unsafe_allow_html=True)
        photos = report.get("photos") or []
        stats = [(ev.get("osm_tag_count", 0), "map tags"),
                 (ev.get("sentences_read") or ev.get("snippet_count", 0), "sentences read"),
                 (sum(p["kept"] for p in photos) if photos else ev.get("image_count", 0), "photos analysed"),
                 (len(report.get("explanations") or []), "guideline clauses")]
        cols = st.columns(4)
        for col, (v, label) in zip(cols, stats):
            col.markdown(f"<div class='stat'><div class='v'>{v}</div><div class='l'>{label}</div></div>",
                         unsafe_allow_html=True)
    with right:
        score, confidence, plevel = for_profile(s)
        st.markdown(gauge(score, plevel, confidence), unsafe_allow_html=True)
        others = " · ".join(f"<span title='{esc(p['label'])}'>{PROFILE_ICONS.get(p['profile'], '•')} "
                            f"<b>{profile_value(p)}</b></span>" for p in s.get("profiles") or [])
        st.markdown(f"<div style='text-align:center;margin:-4px 0 8px' class='muted'>for "
                    f"{esc(PROFILES[ss.profile]['label'].lower())}<br>{others}</div>", unsafe_allow_html=True)
        st.link_button("⬇ PDF report", f"{API}/locations/{loc['location_id']}/report.pdf", use_container_width=True)
        if st.button("⚖ Compare with others", use_container_width=True, key="to_compare"):
            open_compare([loc["location_id"]])

    rec = report.get("recommendation") or {}
    if rec.get("triggered"):
        alts = rec.get("alternatives") or []
        found = f" The discovery agent found {rec['discovered']} places nearby and assessed " \
                f"{', '.join(rec['assessed'])}." if rec.get("assessed") else ""
        if alts:
            names = " · ".join(f"<b>{esc(a['name'])}</b> ({a['overall_score']:.0f}, {a['distance_km']:.1f} km)"
                               for a in alts)
            st.markdown(f"<div class='card' style='border-left:4px solid #0f766e'>🧭 <b>Recommendation agent:</b> "
                        f"{esc(rec['reason'])}, so it looked for more accessible places nearby.{esc(found)}"
                        f"<div style='margin-top:6px'>{names}</div><div class='muted'>Details in the Nearby tab.</div>"
                        f"</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='card' style='border-left:4px solid #94a3b8'>🧭 <b>Recommendation agent:</b> "
                        f"{esc(rec['reason'])}; no more accessible place with enough evidence was found nearby."
                        f"{esc(found)}</div>", unsafe_allow_html=True)

    if level == "insufficient":
        st.warning("Not enough evidence about this place for a score. Categories without evidence count as a "
                   "neutral 50, so the number is a placeholder, not a verdict.")
    elif level == "low":
        st.info("Little evidence was found, so treat this score as a first indication.")
    if report.get("warnings"):
        with st.expander("Some steps did not complete (this result is not cached)"):
            for w in report["warnings"]:
                st.write("•", w)


def overview_tab(report):
    s = report["scoring"]
    weights = PROFILES[ss.profile].get("weights") or {}
    rows = []
    for c in s["category_scores"]:
        b = band(c["score"]) if c["assessed"] else "none"
        fill = BAND_COLOUR[b]
        w = weights.get(c["category"], c["weight"])
        note = (f"{w:.0%} of the score" if w else "not counted for this profile") + \
               ("" if c["assessed"] else " · no evidence (neutral 50)")
        rows.append(f"<div class='bar-row'><div class='bar-label'>{esc(c['label'] or c['category'])}"
                    f"<small>{note}</small></div><div class='bar'><div style='width:{c['score']:.0f}%;"
                    f"background:{fill};{'opacity:.45' if not c['assessed'] else ''}'></div></div>"
                    f"<div class='bar-val'>{c['score']:.0f}</div></div>")
    st.markdown("<div class='card'>" + "".join(rows) + "</div>", unsafe_allow_html=True)
    st.caption("Each category is scored 0–100 from all evidence combined (sources weighted by reliability and "
               "the models' confidence); the overall score is the weighted sum, with weights set by the chosen "
               "profile (sidebar). A category with no evidence stays at a neutral 50 — missing evidence is never "
               "counted as inaccessible.")


STATUS = {
    ("benefit", "detected"): ("Present", "good"), ("benefit", "not_detected"): ("Missing", "bad"),
    ("barrier", "detected"): ("Barrier present", "bad"), ("barrier", "not_detected"): ("Not present", "good"),
}


def evidence_lines(feature, observations, limit=4):
    lines = []
    for o in sorted((o for o in observations if o["feature"] == feature), key=lambda o: -o["confidence"])[:limit]:
        verdict = "yes" if o["status"] == "detected" else "no"
        text = esc(o["evidence"] if len(o["evidence"]) <= 240 else o["evidence"][:237] + "…")
        if o["source"] == "text":
            url = o.get("source_url")
            where = (f"<a href='{esc(url)}' target='_blank'>{esc(urlsplit(url).netloc.removeprefix('www.'))} ↗</a>"
                     if url else "<span class='muted'>search result</span>")
            lines.append(f"<div class='ev'>📝 <b>text model: {verdict}</b> ({o['confidence']:.0%}) "
                         f"<span class='quote'>“{text}”</span> — {where}</div>")
        elif o["source"] == "user":
            lines.append(f"<div class='ev'>👤 <b>visitors: {verdict}</b> ({o['confidence']:.0%}) {text}</div>")
        elif o["source"] == "image":
            lines.append(f"<div class='ev'>📷 <b>photo model: {verdict}</b> ({o['confidence']:.0%}) "
                         f"{esc(o['evidence'].split(' (')[0].removeprefix('yolo: '))}</div>")
        else:
            lines.append(f"<div class='ev'>🗺️ <b>OpenStreetMap: {verdict}</b> <code>{text}</code></div>")
    return lines


def evidence_tab(report):
    feats = {f["feature"]: f for f in report["scoring"].get("features", [])}
    ordered = [feats[k] for k in FEATURE_ORDER if k in feats]
    found = [f for f in ordered if f["status"] != "not_verified"]
    if not found:
        st.info("No evidence was found about any feature of this place.")
    for f in found:
        label, kind = STATUS.get((f["polarity"], f["status"]), ("Conflicting evidence", "mid"))
        sources = ", ".join(SOURCE_NAMES.get(x, x) for x in f.get("sources", []))
        prob = "" if f.get("probability") is None else f" · P(present) {f['probability']:.0%}"
        body = "".join(evidence_lines(f["feature"], report.get("observations", [])))
        st.markdown(f"<div class='card feature {kind}'><b>{esc(f['label'])}</b> {chip(label, kind)}"
                    f"<span class='muted'>from {esc(sources)}{prob}</span>{body}</div>", unsafe_allow_html=True)
    unverified = [f["label"] for f in ordered if f["status"] == "not_verified"]
    if unverified:
        st.markdown("<div class='muted'><b>Not verified</b> (no evidence either way; never counted as absent): "
                    + "".join(chip(x, "none") for x in unverified) + "</div>", unsafe_allow_html=True)
    feedback_form(report, ordered)


def feedback_form(report, features):
    """Visitors confirm or dispute a feature; the place is re-scored at once."""
    loc = report["location"]
    with st.container(border=True):
        st.markdown("**Been there? Report what you saw** <span class='muted'>— your report is stored and counts as a "
                    "separate evidence source (visitors); the score updates immediately.</span>", unsafe_allow_html=True)
        with st.form(f"feedback_{loc['location_id']}", clear_on_submit=True, border=False):
            c1, c2 = st.columns([1.4, 1])
            labels = {f["feature"]: f["label"] for f in features}
            feature = c1.selectbox("Feature", list(labels), format_func=lambda k: labels[k])
            verdict = c2.radio("This place…", ["present", "absent"], horizontal=True,
                               format_func=lambda v: "has it" if v == "present" else "doesn't have it")
            comment = st.text_input("Comment (optional)", max_chars=300, placeholder="e.g. ramp at gate 2, quite steep")
            sent = st.form_submit_button("Submit report", type="primary")
        if sent:
            try:
                ss.report = call("POST", f"/locations/{loc['location_id']}/feedback",
                                 json={"feature": feature, "verdict": verdict, "comment": comment or None}, timeout=120)
            except BackendError as e:
                st.error(str(e))
            else:
                ss["feedback_msg"] = f"Thanks! Your report about “{labels[feature]}” was added and the place re-scored."
                ss.places_token += 1
                st.rerun()
        msg = ss.pop("feedback_msg", None)
        if msg:
            st.success(msg)


BOX_COLOURS = {"ramp": (22, 163, 74), "stairs": (220, 38, 38), "handrail": (37, 99, 235), "lift": (147, 51, 234),
               "escalator": (100, 116, 139), "wheelchair_symbol": (14, 165, 233),
               "accessible_parking_sign": (234, 179, 8), "door": (249, 115, 22)}


def with_boxes(data: bytes, detections: list[dict]):
    from PIL import Image, ImageDraw
    img = Image.open(io.BytesIO(data)).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    line = max(2, w // 250)
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        colour = BOX_COLOURS.get(d["label"], (0, 0, 0))
        draw.rectangle([x1 * w, y1 * h, x2 * w, y2 * h], outline=colour, width=line)
        tag = f"{d['label'].replace('_', ' ')} {d['confidence']:.0%}"
        tw = draw.textlength(tag) + 8
        draw.rectangle([x1 * w, max(0, y1 * h - 16), x1 * w + tw, max(16, y1 * h)], fill=colour)
        draw.text((x1 * w + 4, max(0, y1 * h - 15)), tag, fill=(255, 255, 255))
    return img


def photos_tab(report):
    photos = report.get("photos") or []
    if not photos:
        st.info("No usable photos of this place were found (Wikimedia Commons, official website, web image search).")
        return
    kept = [p for p in photos if p["kept"]]
    rejected = [p for p in photos if not p["kept"]]
    st.markdown(f"<div class='muted'><b>{len(kept)}</b> photos analysed by our photo model (YOLOv8 fine-tuned on "
                f"accessibility datasets) after a CLIP scene check · <b>{len(rejected)}</b> rejected</div>",
                unsafe_allow_html=True)
    cols = st.columns(2)
    for i, p in enumerate(kept):
        found = ", ".join(f"{d['label'].replace('_', ' ')} {d['confidence']:.0%}" for d in p["detections"]) or "nothing found"
        caption = f"Photo {i + 1} · {p.get('scene') or 'scene unknown'} · {found}"
        data = photo_bytes(p["url"])
        with cols[i % 2]:
            if data is None:
                st.image(thumb(p["url"]), caption=caption, use_container_width=True)
            else:
                st.image(with_boxes(data, p["detections"]), caption=caption, use_container_width=True)
    if rejected:
        with st.expander(f"Rejected photos ({len(rejected)})"):
            for p in rejected:
                st.markdown(f"- {esc(p['reason'])} — [{esc(p['url'].rsplit('/', 1)[-1][:60])}]({p['url']})")
    st.caption("Photos: Wikimedia Commons (various authors, free licences), the place's official website, and web "
               "image search results whose page names the place in Pune. Photos stay with their owners: we link to "
               "them and analyse them, but never keep a copy.")


def guidelines_tab(report):
    explanations = report.get("explanations", [])
    if not explanations:
        st.info("No guideline explanations for this assessment.")
        return
    labels = {f["feature"]: f["label"] for f in report["scoring"].get("features", [])}
    st.caption("Harmonised Guidelines & Standards for Universal Accessibility in India 2021 (MoHUA). Clauses are "
               "found by hybrid retrieval (BM25 + MiniLM embeddings in pgvector, re-ranked by a cross-encoder); the "
               "requirement is quoted word for word, so every number is the guideline's own.")
    for e in explanations:
        st.markdown(f"<div class='card'><b>{esc(labels.get(e['feature'], e['feature']))}</b>"
                    f"<div style='margin-top:6px'>{esc(e['explanation'])}</div></div>", unsafe_allow_html=True)
        for c in e["citations"]:
            with st.expander(f"Clause {c['clause']} — {c['source']}"):
                st.write(c["text_excerpt"])


def nearby_tab(report):
    loc = report["location"]
    radius = st.select_slider("Search radius", options=[2, 5, 10, 20, 30], value=10, format_func=lambda v: f"{v} km")
    try:
        data = call("GET", f"/locations/{loc['location_id']}/alternatives",
                    params={"radius_km": radius, "limit": 5, "profile": ss.profile})
    except BackendError as e:
        st.error(str(e))
        return
    alts, heading = data["alternatives"], "More accessible places nearby"
    if not alts:
        try:
            alts = call("GET", f"/locations/{loc['location_id']}/alternatives",
                        params={"radius_km": radius, "limit": 5, "better_only": "false",
                                "profile": ss.profile})["alternatives"]
        except BackendError:
            alts = []
        heading = "Other assessed places of this kind nearby (not more accessible by our evidence)"

    points = [{"name": loc["name"], "lat": loc["latitude"], "lon": loc["longitude"],
               "score": score_text(report["scoring"]), "colour": [220, 38, 38], "r": 150}]
    points += [{"name": a["name"], "lat": a["latitude"], "lon": a["longitude"],
                "score": score_text(a), "colour": [15, 118, 110], "r": 120} for a in alts]
    layer = pdk.Layer("ScatterplotLayer", data=points, get_position="[lon, lat]", get_fill_color="colour",
                      get_radius="r", radius_min_pixels=7, pickable=True)
    st.pydeck_chart(pdk.Deck(layers=[layer], map_provider="carto", map_style="light",
                             initial_view_state=pdk.ViewState(latitude=loc["latitude"], longitude=loc["longitude"],
                                                              zoom=12),
                             tooltip={"text": "{name}\nscore {score}"}), height=320)
    st.caption("🔴 this place · 🟢 suggestions")

    if alts:
        st.markdown(f"#### {heading}")
    else:
        st.info(data.get("note") or "No alternatives found.")
    for a in alts:
        diff = a.get("score_difference")
        delta = "" if diff is None else f"<span class='chip {'good' if diff > 0 else 'none'}'>{diff:+.0f}</span>"
        reasons = "".join(f"<div class='ev'>• {esc(r)}</div>" for r in a["reasons"])
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"<div class='card'><b>{esc(a['name'])}</b> "
                    f"<span style='font-weight:800;color:{BAND_COLOUR[band(for_profile(a)[0], for_profile(a)[2])]}'>"
                    f"{score_text(a)}</span> {delta}<div class='muted'>{esc(a.get('address') or '')}</div>"
                    f"{reasons}</div>", unsafe_allow_html=True)
        if c2.button("Open", key=f"open_{a['location_id']}", use_container_width=True):
            select(a["location_id"])
            st.rerun()
        if c2.button("⚖ Compare", key=f"cmp_{a['location_id']}", use_container_width=True):
            open_compare([loc["location_id"], a["location_id"]], replace=True)

    with st.container(border=True):
        st.markdown(f"**Find more places nearby** <span class='muted'>— the discovery agent looks up every "
                    f"{esc(loc['category'].replace('_', ' '))} OpenStreetMap knows around this place, stores them and "
                    "assesses up to 3 new ones (about a minute each).</span>", unsafe_allow_html=True)
        d1, d2 = st.columns([2, 1])
        disc_radius = d1.select_slider("Discovery radius", options=[1, 2, 3, 5], value=3,
                                       format_func=lambda v: f"{v} km")
        if d2.button("Discover & assess", key="discover", use_container_width=True, type="primary"):
            with st.spinner("Searching OpenStreetMap and assessing new places…"):
                try:
                    found = call("POST", f"/locations/{loc['location_id']}/discover",
                                 params={"radius_km": disc_radius, "assess": 3}, timeout=900)
                except BackendError as e:
                    st.error(str(e))
                else:
                    ss["discovery_msg"] = (
                        f"OpenStreetMap: {found['found']} places of this kind within {disc_radius} km "
                        f"({found['stored_new']} new). Assessed now: "
                        + (", ".join(f"{p['name']} ({p['overall_score']:.0f}, {p['evidence_level']} evidence)"
                                     if p.get("overall_score") is not None else p["name"]
                                     for p in found.get("assessed_places", [])) or "none") + ".",
                        found["failed"])
                    places.clear()
                    ss.places_token += 1
                    st.rerun()
        msg = ss.pop("discovery_msg", None)
        if msg:
            st.success(msg[0])
            for f in msg[1]:
                st.warning(f"Not assessed: {f}")


def how_tab(report):
    trace = report.get("trace") or []
    if trace:
        st.markdown("#### This assessment, step by step (LangGraph)")
        icons = {"ok": "✅", "skipped": "⏭️", "failed": "⚠️"}
        st.markdown("".join(
            f"<div class='ev'>{icons.get(t['status'], '•')} <b>{esc(t['agent'])}</b> "
            f"<span class='muted'>{t['seconds']:.1f} s</span> — {esc(t['detail'])}</div>" for t in trace),
            unsafe_allow_html=True)
        st.caption("Text, image and user-feedback analysis run as parallel branches of the graph; after scoring and "
                   "the guideline step, a conditional edge sends places scoring below 60 to the Recommendation agent.")
    st.markdown("#### The agents")
    st.markdown("""<div class="flow">
<div class="step"><b>1 · Location</b>OpenStreetMap / Nominatim, pinned OSM object</div>
<div class="step"><b>2 · Evidence</b>OSM tags, Google results (Serper), result pages, official website; photos from Commons, the website and image search</div>
<div class="step"><b>3 · Text model</b>DeBERTa-v3 NLI fine-tuned on Pune sentences: is it about this place? which features?</div>
<div class="step"><b>4 · Photo model</b>OpenCV checks → CLIP scene filter → YOLOv8 fine-tuned (8 classes)</div>
<div class="step"><b>5 · Fusion & score</b>source-weighted probabilities, 7 weighted categories, confidence</div>
<div class="step"><b>6 · Guidelines (RAG)</b>BM25 + MiniLM/pgvector + cross-encoder; verbatim clause quotes</div>
<div class="step"><b>7 · Recommendations</b>PostGIS radius search + OpenStreetMap discovery agent</div>
<div class="step"><b>8 · Report & feedback</b>PDF report from templates; visitor reports re-score the place</div>
</div>""", unsafe_allow_html=True)
    facts = model_facts()
    tm, pm, rt = facts.get("text_model"), facts.get("photo_model"), facts.get("retrieval")
    if tm:
        st.markdown(f"#### Text model — {tm['test_sentences']} test sentences from places it never saw")
        st.dataframe([{"Method": r["method"], "Right place (accuracy)": r["about_accuracy"],
                       "Precision": r["precision"], "Recall": r["recall"], "F1": r["f1"]} for r in tm["rows"]],
                     hide_index=True, use_container_width=True)
    if pm:
        o = pm["overall"]
        st.markdown(f"#### Photo model — YOLOv8 ({pm['base_model']}), {pm['epochs']} epochs, scored on the "
                    f"held-out {pm['evaluated_on']} split: mAP50 {o['map50']:.2f}")
        st.dataframe([{"Class": c.replace("_", " "), "Boxes": m.get("boxes"), "Precision": m["precision"],
                       "Recall": m["recall"], "mAP50": m["map50"]} for c, m in (pm.get("per_class") or {}).items()],
                     hide_index=True, use_container_width=True)
    if rt:
        st.markdown("#### Guideline retrieval — 30 questions over all 294 clauses")
        st.dataframe([{"Method": r["method"], "Precision@3": r["precision_at_3"], "MRR": r["mrr"]} for r in rt],
                     hide_index=True, use_container_width=True)
    evaluation = facts.get("evaluation")
    if evaluation:
        st.markdown(f"#### Evaluation on the 20 benchmark places ({esc(evaluation.get('generated', ''))})")
        rows = []
        for sc in evaluation.get("scores") or []:
            if sc.get("n"):
                rows.append({"Check": f"Score vs human rating — {sc['label']}", "n": sc["n"],
                             "Result": f"MAE {sc['mae']:.1f} points · Spearman "
                                       + ("n/a" if sc.get("spearman") is None else f"{sc['spearman']:.2f}")})
        f = evaluation.get("features") or {}
        if f.get("facts"):
            rows.append({"Check": "Features vs Google Maps accessibility attributes", "n": f["facts"],
                         "Result": f"verdict on {f['verdicts']} ({f['verdicts'] / f['facts']:.0%}), agree on "
                                   f"{f['agree']} ({(f['agree'] / f['verdicts']) if f['verdicts'] else 0:.0%}); "
                                   f"'yes' called absent: {f['false_absent']}"})
        r = evaluation.get("recommendations") or {}
        if r.get("low_score_places"):
            rows.append({"Check": "Recommendations for places scoring below 60", "n": r["low_score_places"],
                         "Result": f"{r['places_with_an_alternative']} got alternatives ({r['suggestions']} suggestions); "
                                   + (f"{r['share_better']:.0%} better, mean +{r['mean_gain']:.0f} points, "
                                      f"{r['mean_distance_km']:.1f} km away" if r.get("suggestions") else "none found")})
        if rows:
            st.dataframe(rows, hide_index=True, use_container_width=True)
    with st.expander("What each source said for this place"):
        for source, status in (report["evidence"].get("sources") or {}).items():
            st.write(f"**{source}**: {status}")
    stamp = report.get("generated_at", "")[:16].replace("T", " ")
    st.caption(f"Assessed {stamp} UTC · pipeline {report.get('pipeline_version') or '-'} · no LLM is used anywhere.")



# ── compare page ────────────────────────────────────────────────────────
FEATURE_CELL = {
    ("benefit", "detected"): ("✅", "yes"), ("benefit", "not_detected"): ("❌", "missing"),
    ("barrier", "detected"): ("⛔", "present"), ("barrier", "not_detected"): ("✅", "none"),
}


def feature_cell(f: dict) -> str:
    if f["status"] == "not_verified":
        return "<span class='muted'>· unknown</span>"
    if f["status"] == "uncertain":
        return "⚠️ conflicting"
    icon, word = FEATURE_CELL.get((f["polarity"], f["status"]), ("?", f["status"]))
    return f"{icon} {word}"


def distance_km(a: dict, b: dict) -> float:
    from math import asin, cos, radians, sin, sqrt
    la1, lo1, la2, lo2 = map(radians, (a["latitude"], a["longitude"], b["latitude"], b["longitude"]))
    h = sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * asin(sqrt(h))


def compare_page():
    st.markdown("## ⚖ Compare places")
    names = {p["location_id"]: p["name"] for p in assessed}
    if ss.pop("compare_dirty", False) or "compare_pick" not in ss:
        ss.compare_pick = [i for i in ss.compare if i in names]
    picked = st.multiselect("Places to compare (2 or 3)", list(names), max_selections=3, key="compare_pick",
                            format_func=names.get, placeholder="Pick assessed places")
    ss.compare = picked
    if len(picked) < 2:
        st.info("Pick two or three assessed places — or open a place and press “Compare with others”.")
        return
    try:
        reports = [latest_assessment(i) for i in picked]
    except BackendError as e:
        st.error(str(e))
        return
    reports = [r for r in reports if r]
    profile = PROFILES[ss.profile]
    who = profile["label"].lower()

    scored = [(for_profile(r["scoring"]), r) for r in reports]
    ranked = sorted([x for x in scored if x[0][2] != "insufficient"], key=lambda x: -x[0][0])
    best_id = ranked[0][1]["location"]["location_id"] if ranked else None

    # verdict, by template
    if ranked:
        (top_score, _, _), top = ranked[0]
        rest = ", ".join(f"{esc(r['location']['name'])} {sc[0]:.0f}" for sc, r in ranked[1:])
        lines = [f"For the <b>{esc(who)}</b> profile, <b>{esc(top['location']['name'])}</b> scores highest "
                 f"(<b>{top_score:.0f}</b>{' vs ' + rest if rest else ''})."]
        if len(ranked) > 1:
            runner = ranked[1][1]
            mine = {c["category"]: c for c in top["scoring"]["category_scores"]}
            gains = []
            for c in runner["scoring"]["category_scores"]:
                m = mine.get(c["category"])
                w = (profile.get("weights") or {}).get(c["category"], c["weight"])
                if m and m["assessed"] and c["assessed"] and w and m["score"] - c["score"] >= 10:
                    gains.append((w * (m["score"] - c["score"]), f"{(m['label'] or m['category']).lower()} "
                                                                 f"({m['score']:.0f} vs {c['score']:.0f})"))
            if gains:
                lines.append("It is better at " + ", ".join(g for _, g in sorted(gains, reverse=True)[:3]) +
                             f" than {esc(runner['location']['name'])}.")
            theirs = {c["category"]: c for c in runner["scoring"]["category_scores"]}
            losses = []
            for c in top["scoring"]["category_scores"]:
                t = theirs.get(c["category"])
                w = (profile.get("weights") or {}).get(c["category"], c["weight"])
                if t and t["assessed"] and c["assessed"] and w and t["score"] - c["score"] >= 5:
                    losses.append((w * (t["score"] - c["score"]),
                                   f"{(t['label'] or t['category']).lower()} ({t['score']:.0f} vs {c['score']:.0f})"))
            if losses:
                lines.append(f"{esc(runner['location']['name'])} is better at "
                             + ", ".join(g for _, g in sorted(losses, reverse=True)[:2]) + ".")
        unknown = [r["location"]["name"] for sc, r in scored if sc[2] == "insufficient"]
        if unknown:
            lines.append("Not enough evidence to score: " + ", ".join(esc(u) for u in unknown) + ".")
        if len(reports) == 2:
            lines.append(f"They are {distance_km(reports[0]['location'], reports[1]['location']):.1f} km apart.")
        st.markdown("<div class='card' style='border-left:4px solid #0f766e'>🧭 " + " ".join(lines) + "</div>",
                    unsafe_allow_html=True)

    # headline cards
    cols = st.columns(len(reports))
    for col, ((score, conf, level), r) in zip(cols, scored):
        loc, s = r["location"], r["scoring"]
        with col:
            crown = (chip(f"🏆 best for {who}", "good") if loc["location_id"] == best_id and len(ranked) > 1
                     else "<span class='chip' style='visibility:hidden'>-</span>")
            st.markdown(f"<div class='card' style='text-align:center'><div class='muted'>"
                        f"{CATEGORY_ICONS.get(loc['category'], '📍')} {esc(loc['category'].replace('_', ' '))}</div>"
                        f"<b style='font-size:1.05rem'>{esc(loc['name'])}</b><div>{crown}</div>"
                        f"{gauge(score, level, conf)}"
                        f"<div class='muted' style='margin-top:4px'>"
                        + " · ".join(f"{PROFILE_ICONS.get(p['profile'], '•')} {profile_value(p)}"
                                     for p in s.get("profiles") or [])
                        + f"</div><div style='margin-top:6px'>{chip(s['evidence_level'] + ' evidence', 'outline')}</div>"
                        f"</div>", unsafe_allow_html=True)
            if st.button("Open", key=f"cmp_open_{loc['location_id']}", use_container_width=True):
                select(loc["location_id"])
                st.rerun()

    head = "".join(f"<th>{esc(r['location']['name'])}</th>" for r in reports)
    cols_html = ("<colgroup><col style='width:30%'>"
                 + f"<col style='width:{70 / len(reports):.1f}%'>" * len(reports) + "</colgroup>")

    # categories
    weights = profile.get("weights") or {}
    rows = []
    for i, c0 in enumerate(reports[0]["scoring"]["category_scores"]):
        cats = [r["scoring"]["category_scores"][i] for r in reports]
        top = max((c["score"] for c in cats if c["assessed"]), default=None)
        cells = []
        for c in cats:
            colour = BAND_COLOUR[band(c["score"]) if c["assessed"] else "none"]
            best = " class='best'" if c["assessed"] and c["score"] == top and sum(x["assessed"] for x in cats) > 1 else ""
            value = f"{c['score']:.0f}" if c["assessed"] else "<span class='muted'>no evidence</span>"
            cells.append(f"<td{best}>{value}<div class='mini'><div style='width:{c['score']:.0f}%;background:{colour};"
                         f"{'opacity:.4' if not c['assessed'] else ''}'></div></div></td>")
        w = weights.get(c0["category"], c0["weight"])
        rows.append(f"<tr><td>{esc(c0['label'] or c0['category'])}<br><span class='muted'>"
                    f"{f'{w:.0%} for this profile' if w else 'not counted for this profile'}</span></td>{''.join(cells)}</tr>")
    st.markdown("#### Categories")
    st.markdown(f"<div class='card'><table class='cmp' style='table-layout:fixed;width:100%'>{cols_html}"
                f"<thead><tr><th>Category</th>{head}</tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table></div>", unsafe_allow_html=True)

    # features
    feats = [{f["feature"]: f for f in r["scoring"].get("features", [])} for r in reports]
    rows = []
    for key in FEATURE_ORDER:
        if not any(key in f for f in feats):
            continue
        label = next(f[key]["label"] for f in feats if key in f)
        cells = "".join(f"<td>{feature_cell(f[key]) if key in f else '·'}</td>" for f in feats)
        rows.append(f"<tr><td>{esc(label)}</td>{cells}</tr>")
    st.markdown("#### Features")
    st.markdown(f"<div class='card'><table class='cmp' style='table-layout:fixed;width:100%'>{cols_html}"
                f"<thead><tr><th>Feature</th>{head}</tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table></div>", unsafe_allow_html=True)
    st.caption("✅ present (or barrier absent) · ❌ missing · ⛔ barrier present · ⚠️ sources disagree · "
               "unknown = no evidence either way, never counted as absent. Switch the profile in the sidebar to "
               "re-rank for a different visitor.")

# ── page ────────────────────────────────────────────────────────────────
if ss.page == "compare":
    compare_page()
    st.stop()
if ss.location_id is None:
    home()
    st.stop()

report = ss.report
if report is None or report["location"]["location_id"] != ss.location_id:
    try:
        report = latest_assessment(ss.location_id)
    except BackendError as e:
        st.error(str(e))
        st.stop()
    if report is None:
        st.info("This place has no assessment yet.")
        if st.button("Assess it now", type="primary"):
            with st.spinner("Assessing…"):
                try:
                    ss.report = call("POST", f"/locations/{ss.location_id}/assess", timeout=ASSESS_TIMEOUT)
                except BackendError as e:
                    st.error(str(e))
                    st.stop()
            ss.places_token += 1
            st.rerun()
        st.stop()
    ss.report = report

header(report)
tabs = st.tabs(["Overview", "Evidence", "Photos", "Guidelines", "Nearby", "How it works"])
with tabs[0]:
    overview_tab(report)
with tabs[1]:
    evidence_tab(report)
with tabs[2]:
    photos_tab(report)
with tabs[3]:
    guidelines_tab(report)
with tabs[4]:
    nearby_tab(report)
with tabs[5]:
    how_tab(report)
