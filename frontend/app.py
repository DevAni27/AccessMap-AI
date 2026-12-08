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
from datetime import datetime
from urllib.parse import urlsplit

import altair as alt
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

API = os.environ.get("ACCESSMAP_API", "http://localhost:8000").rstrip("/")
ASSESS_TIMEOUT = 300      # a new place: evidence collection (search, result pages, website) + models

FEATURE_ORDER = [
    "accessible_entrance", "stairs", "ramp", "lift_or_elevator_sign", "handrail",
    "accessible_toilet_sign", "accessible_parking_sign", "pathway_obstruction",
    "accessible_internal_movement", "accessible_seating",
]
SOURCE_NAMES = {"osm": "OpenStreetMap", "text": "Web text", "image": "Photos"}
LEVEL_COLOURS = {"high": "green", "moderate": "blue", "low": "orange", "insufficient": "red"}

st.set_page_config(page_title="AccessMap AI", page_icon="♿", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1200px;}
  .score {font-size: 3.2rem; font-weight: 700; line-height: 1;}
  .muted {color: #6b7280; font-size: 0.9rem;}
  .reason {margin: 0.1rem 0;}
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


def latest_assessment(location_id: str):
    try:
        return call("GET", f"/locations/{location_id}/assessment")
    except BackendError as e:
        if "No assessment yet" in str(e):
            return None
        raise


def latest_images(location_id: str) -> list[str]:
    runs = call("GET", f"/locations/{location_id}/evidence")
    if not runs:
        return []
    runs.sort(key=lambda r: r["created_at"])
    return runs[-1].get("image_urls") or []


_COMMONS = re.compile(r"^https://upload\.wikimedia\.org/wikipedia/commons/([0-9a-f])/([0-9a-f]{2})/([^/?#]+)$")


def thumb(url: str, width: int = 500) -> str:
    url = url.split("?", 1)[0].split("#", 1)[0]          # Commons appends ?utm_source=... tracking
    m = _COMMONS.match(url)
    if not m:
        return url
    a, ab, name = m.groups()
    return f"https://upload.wikimedia.org/wikipedia/commons/thumb/{a}/{ab}/{name}/{width}px-{name}"


# ── state ───────────────────────────────────────────────────────────────
ss = st.session_state
ss.setdefault("location_id", None)
ss.setdefault("report", None)
ss.setdefault("places_token", 0)


def select(location_id: str):
    ss.location_id = location_id
    ss.report = None


# ── sidebar: search + stored places ────────────────────────────────────
with st.sidebar:
    st.title("AccessMap AI")
    st.caption("Evidence-based wheelchair accessibility for places in Pune, "
               "with guideline citations and better nearby alternatives.")

    with st.form("search"):
        query = st.text_input("Assess a place", placeholder="e.g. Ruby Hall Clinic Pune")
        refresh = st.checkbox("Collect fresh evidence", help="Ignore the stored assessment and search again (slower).")
        go = st.form_submit_button("Assess", type="primary", use_container_width=True)

    if go and query.strip():
        with st.spinner("Finding the place, collecting map data, web text and photos, analysing… "
                        "(up to 2 minutes for a new place)"):
            try:
                report = call("POST", "/assess", timeout=ASSESS_TIMEOUT,
                              json={"query": query.strip(), "refresh": refresh})
                ss.location_id = report["location"]["location_id"]
                ss.report = report
                ss.places_token += 1
            except BackendError as e:
                st.error(str(e))

    st.divider()
    try:
        all_places = places(ss.places_token)
    except BackendError as e:
        st.error(str(e))
        st.stop()

    assessed = [p for p in all_places if p["overall_score"] is not None]
    categories = sorted({p["category"] for p in assessed})
    st.subheader(f"Assessed places ({len(assessed)})")
    chosen_cat = st.selectbox("Category", ["All"] + categories, label_visibility="collapsed")
    shown = [p for p in assessed if chosen_cat == "All" or p["category"] == chosen_cat]
    for p in shown:
        level = p.get("evidence_level") or "insufficient"
        score = "—" if level == "insufficient" else f"{p['overall_score']:.0f}"
        label = f"{score}  ·  {p['name']}"
        if st.button(label, key=f"pick_{p['location_id']}", use_container_width=True,
                     type="primary" if p["location_id"] == ss.location_id else "secondary",
                     help=f"{p['category']} · {level} evidence"):
            select(p["location_id"])
            st.rerun()


# ── main ────────────────────────────────────────────────────────────────
def score_header(report):
    s = report["scoring"]
    loc = report["location"]
    level = s["evidence_level"]
    st.markdown(f"## {loc['name']}")
    st.markdown(f"<span class='muted'>{loc['category'].replace('_', ' ').title()} · {loc.get('address') or ''}</span>",
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.4])
    with c1:
        st.markdown("<span class='muted'>Accessibility score</span>", unsafe_allow_html=True)
        st.markdown(f"<div class='score'>{s['overall_score']:.0f}<span class='muted'> / 100</span></div>",
                    unsafe_allow_html=True)
    c2.metric("Evidence", level.title())
    c3.metric("Confidence", f"{s['confidence_score']:.0f}%")
    ev = report["evidence"]
    c4.markdown("<span class='muted'>Evidence used</span>", unsafe_allow_html=True)
    c4.markdown(f"{ev['osm_tag_count']} map tags  \n{ev['snippet_count'] + ev.get('sentence_count', 0)} web texts  \n{ev['image_count']} photos")

    if level == "insufficient":
        st.warning("Not enough evidence about this place. Categories without evidence count as a neutral 50, "
                   "so this score is a placeholder, not a verdict.")
    elif level == "low":
        st.info("Little evidence was found, so treat this score as a first indication.")
    if report.get("warnings"):
        with st.expander("Some steps did not complete (this result was not cached)", expanded=False):
            for w in report["warnings"]:
                st.write("•", w)
    stamp = report.get("generated_at", "")[:16].replace("T", " ")
    st.caption(f"Assessed {stamp} UTC" + (" · served from cache" if report.get("cached") else ""))


def breakdown_tab(report):
    rows = []
    for c in report["scoring"]["category_scores"]:
        rows.append({"Category": c["label"] or c["category"], "Score": round(c["score"]),
                     "Weight": f"{c['weight']:.0%}",
                     "Evidence": "assessed" if c["assessed"] else "no evidence (neutral 50)"})
    df = pd.DataFrame(rows)
    chart = (alt.Chart(df).mark_bar(cornerRadiusEnd=3, height=22)
             .encode(x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 100]), title="Score (0-100)"),
                     y=alt.Y("Category:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                     color=alt.Color("Evidence:N", title=None, legend=alt.Legend(orient="bottom"),
                                     scale=alt.Scale(domain=["assessed", "no evidence (neutral 50)"],
                                                     range=["#1d4ed8", "#cbd5e1"])),
                     tooltip=["Category", "Score", "Weight", "Evidence"])
             .properties(height=300))
    rule = alt.Chart(pd.DataFrame({"x": [50]})).mark_rule(strokeDash=[4, 4], color="#94a3b8").encode(x="x:Q")
    st.altair_chart(chart + rule, use_container_width=True)
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.caption("Each category is scored 0-100 from the combined evidence; the overall score is the weighted sum. "
               "A category with no evidence is shown at a neutral 50 instead of being treated as inaccessible.")


STATUS_TEXT = {
    ("benefit", "detected"): ":green[Present]",
    ("benefit", "not_detected"): ":red[Absent]",
    ("barrier", "detected"): ":red[Barrier present]",
    ("barrier", "not_detected"): ":green[Not present]",
}


def evidence_lines(feature, observations, limit=4):
    """Each piece of evidence for a feature: the OSM tag, or the sentence the
    text model read with a link to the page it is on."""
    lines = []
    for o in sorted((o for o in observations if o["feature"] == feature), key=lambda o: -o["confidence"])[:limit]:
        verdict = "says yes" if o["status"] == "detected" else "says no"
        text = html.escape(o["evidence"] if len(o["evidence"]) <= 220 else o["evidence"][:217] + "...")
        if o["source"] == "text":
            url = o.get("source_url")
            where = (f"<a href='{html.escape(url, quote=True)}' target='_blank'>{html.escape(urlsplit(url).netloc)}</a>"
                     if url else "search result")
            lines.append(f"<span class='muted'>• text model {verdict} ({o['confidence']:.2f}): “{text}” — {where}</span>")
        else:
            lines.append(f"<span class='muted'>• {SOURCE_NAMES.get(o['source'], o['source'])} {verdict}: {text}</span>")
    return lines


def features_tab(report):
    feats = {f["feature"]: f for f in report["scoring"].get("features", [])}
    ordered = [feats[k] for k in FEATURE_ORDER if k in feats] + [f for k, f in feats.items() if k not in FEATURE_ORDER]
    with_evidence = [f for f in ordered if f["status"] != "not_verified"]
    unverified = [f["label"] for f in ordered if f["status"] == "not_verified"]
    if not with_evidence:
        st.info("No evidence was found about any feature of this place.")
    for f in with_evidence:
        status = STATUS_TEXT.get((f["polarity"], f["status"]), ":orange[Uncertain - weak or conflicting evidence]")
        sources = ", ".join(SOURCE_NAMES.get(s, s) for s in f.get("sources", []))
        with st.container(border=True):
            st.markdown(f"**{f['label']}** &nbsp; {status} &nbsp; <span class='muted'>from {sources}</span>",
                        unsafe_allow_html=True)
            for line in evidence_lines(f["feature"], report.get("observations", [])):
                st.markdown(line, unsafe_allow_html=True)
    if unverified:
        st.markdown(f"**Not verified** <span class='muted'>(no evidence either way; never counted as absent):</span> "
                    f"{', '.join(unverified)}", unsafe_allow_html=True)


def guidelines_tab(report):
    explanations = report.get("explanations", [])
    if not explanations:
        st.info("No guideline explanations for this assessment.")
        return
    labels = {f["feature"]: f["label"] for f in report["scoring"].get("features", [])}
    st.caption("Grounded in the Harmonised Guidelines & Standards for Universal Accessibility in India 2021 (MoHUA). "
               "Clauses are found by hybrid retrieval (BM25 + MiniLM embeddings in pgvector, re-ranked by a "
               "cross-encoder); the requirement is quoted word for word, so every number is the guideline's own.")
    for e in explanations:
        st.markdown(f"**{labels.get(e['feature'], e['feature'])}**")
        st.write(e["explanation"])
        for c in e["citations"]:
            with st.expander(f"Clause {c['clause']} — {c['source']}"):
                st.write(c["text_excerpt"])


BOX_COLOURS = {"ramp": (22, 163, 74), "stairs": (220, 38, 38), "handrail": (37, 99, 235), "lift": (147, 51, 234),
               "escalator": (100, 116, 139), "wheelchair_symbol": (14, 165, 233),
               "accessible_parking_sign": (234, 179, 8), "door": (249, 115, 22)}


@st.cache_data(ttl=3600, show_spinner=False)
def photo_bytes(url: str) -> bytes | None:
    try:
        r = requests.get(thumb(url, 960), timeout=20,
                         headers={"User-Agent": "AccessMapAI/0.1 (https://github.com/DevAni27/AccessMap-AI; college project)"})
        r.raise_for_status()
        return r.content
    except requests.RequestException:
        return None


def with_boxes(data: bytes, detections: list[dict]):
    """The photo with the photo model's boxes and labels drawn on it."""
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


def photos_tab(location_id, report):
    photos = report.get("photos") or []
    if not photos:                                   # an assessment from before the photo model
        try:
            urls = latest_images(location_id)
        except BackendError as e:
            st.error(str(e))
            return
        if not urls:
            st.info("No usable photos of this place were found (Wikimedia Commons, official website).")
            return
        cols = st.columns(3)
        for i, u in enumerate(urls):
            cols[i % 3].image(thumb(u), caption=f"Photo {i + 1}", use_container_width=True)
        return

    kept = [p for p in photos if p["kept"]]
    rejected = [p for p in photos if not p["kept"]]
    seen = [o for o in report.get("observations", []) if o["source"] == "image"]
    st.markdown(f"**{len(kept)} photos analysed** by our photo model (YOLOv8 fine-tuned on accessibility "
                f"datasets) after a CLIP scene check; {len(rejected)} rejected.")
    if seen:
        for o in seen:
            verdict = "seen" if o["status"] == "detected" else "not seen at the entrance"
            st.markdown(f"- **{o['feature'].replace('_', ' ')}**: {verdict} ({o['confidence']:.0%}) — "
                        f"{html.escape(o['evidence'].split(' (')[0].removeprefix('yolo: '))}")
    else:
        st.caption("The photo model found no accessibility features in these photos.")
    cols = st.columns(2)
    for i, p in enumerate(kept):
        data = photo_bytes(p["url"])
        found = ", ".join(f"{d['label'].replace('_', ' ')} {d['confidence']:.0%}" for d in p["detections"]) or "nothing found"
        caption = f"Photo {i + 1} · {p.get('scene') or 'scene unknown'} · {found}"
        if data is None:
            cols[i % 2].image(thumb(p["url"]), caption=caption, use_container_width=True)
        else:
            cols[i % 2].image(with_boxes(data, p["detections"]), caption=caption, use_container_width=True)
    if rejected:
        with st.expander(f"Rejected photos ({len(rejected)})"):
            for p in rejected:
                st.markdown(f"- {html.escape(p['reason'])} — [{html.escape(p['url'].rsplit('/', 1)[-1][:60])}]({p['url']})")
    st.caption("Photos: Wikimedia Commons (various authors, free licences) and the place's official website.")


def alternatives_tab(report):
    loc = report["location"]
    radius = st.select_slider("Search radius", options=[2, 5, 10, 20, 30], value=10, format_func=lambda v: f"{v} km")
    try:
        data = call("GET", f"/locations/{loc['location_id']}/alternatives",
                    params={"radius_km": radius, "limit": 5})
    except BackendError as e:
        st.error(str(e))
        return
    alts = data["alternatives"]

    points = [{"name": loc["name"], "lat": loc["latitude"], "lon": loc["longitude"],
               "score": f"{report['scoring']['overall_score']:.0f}", "colour": [220, 38, 38], "r": 140}]
    points += [{"name": a["name"], "lat": a["latitude"], "lon": a["longitude"],
                "score": f"{a['overall_score']:.0f}", "colour": [22, 163, 74], "r": 110} for a in alts]
    layer = pdk.Layer("ScatterplotLayer", data=points, get_position="[lon, lat]", get_fill_color="colour",
                      get_radius="r", radius_min_pixels=7, pickable=True)
    st.pydeck_chart(pdk.Deck(
        layers=[layer], map_provider="carto", map_style="light",
        initial_view_state=pdk.ViewState(latitude=loc["latitude"], longitude=loc["longitude"], zoom=11.5),
        tooltip={"text": "{name}\nscore {score}"}), height=340)
    st.caption("Red: this place · Green: suggested alternatives")

    with st.container(border=True):
        st.markdown("**Find more places nearby**  \n<span class='muted'>The discovery agent looks up every "
                    f"{loc['category'].replace('_', ' ')} OpenStreetMap knows around this place, stores them and "
                    "assesses up to 3 new ones (about a minute each).</span>", unsafe_allow_html=True)
        d1, d2 = st.columns([2, 1])
        disc_radius = d1.select_slider("Discovery radius", options=[1, 2, 3, 5], value=3, format_func=lambda v: f"{v} km")
        if d2.button("Discover & assess", key="discover", use_container_width=True):
            with st.spinner("Searching OpenStreetMap and assessing new places..."):
                try:
                    found = call("POST", f"/locations/{loc['location_id']}/discover",
                                 params={"radius_km": disc_radius, "assess": 3}, timeout=900)
                except BackendError as e:
                    st.error(str(e))
                else:
                    st.session_state["discovery_msg"] = (
                        f"OpenStreetMap: {found['found']} places of this kind within {disc_radius} km "
                        f"({found['stored_new']} new). Assessed now: "
                        + (", ".join(f"{p['name']} ({p['overall_score']:.0f}, {p['evidence_level']} evidence)"
                                     if p.get("overall_score") is not None else p["name"]
                                     for p in found.get("assessed_places", [])) or "none") + ".",
                        found["failed"])
                    places.clear()
                    st.rerun()
        msg = st.session_state.pop("discovery_msg", None)
        if msg:
            st.success(msg[0])
            for f in msg[1]:
                st.warning(f"Not assessed: {f}")

    if not alts:
        st.info(data.get("note") or "No alternatives found.")
        try:
            others = call("GET", f"/locations/{loc['location_id']}/alternatives",
                          params={"radius_km": radius, "limit": 5, "better_only": "false"})["alternatives"]
        except BackendError:
            others = []
        if not others:
            return
        st.markdown("**Other assessed places of this kind nearby** <span class='muted'>(not more accessible "
                    "than this one by our evidence)</span>", unsafe_allow_html=True)
        alts = others
    for a in alts:
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            c1.markdown(f"**{a['name']}**  \n<span class='muted'>{a.get('address') or ''}</span>",
                        unsafe_allow_html=True)
            c2.metric("Score", f"{a['overall_score']:.0f}",
                      delta=None if a["score_difference"] is None else f"{a['score_difference']:+.0f}")
            for r in a["reasons"]:
                c1.markdown(f"<div class='reason'>• {r}</div>", unsafe_allow_html=True)
            if c2.button("Open", key=f"open_{a['location_id']}"):
                select(a["location_id"])
                st.rerun()


def sources_footer(report):
    with st.expander("How this was assessed"):
        for source, status in (report["evidence"].get("sources") or {}).items():
            st.write(f"**{source}**: {status}")
        st.write("Agents: location resolution (OpenStreetMap) → evidence retrieval (OSM tags, web search, "
                 "Wikimedia Commons) → text analysis (OSM rules + our fine-tuned DeBERTa text model, every finding linked to its sentence) → image analysis "
                 "(CLIP scene check + our fine-tuned YOLOv8) → evidence fusion & scoring → guideline verification (RAG over the "
                 "Harmonised Guidelines 2021: BM25 + MiniLM embeddings in pgvector + cross-encoder re-ranking, "
                 "requirements quoted word for word) → recommendations (PostGIS, plus a discovery agent that finds "
                 "and assesses nearby places from OpenStreetMap). No LLM is used.")


if ss.location_id is None:
    st.markdown("## Find out how accessible a place is — before you go")
    st.write("Search for a place in Pune on the left, or pick one that has already been assessed. "
             "AccessMap AI gathers map data, web text and photos, scores seven accessibility categories, "
             "cites the national accessibility guidelines and suggests more accessible places nearby.")
    st.stop()

report = ss.report
if report is None or report["location"]["location_id"] != ss.location_id:
    try:
        report = latest_assessment(ss.location_id)
    except BackendError as e:
        st.error(str(e))
        st.stop()
    ss.report = report
if report is None:
    st.info("This place has not been assessed yet. Search for it on the left to assess it.")
    st.stop()

score_header(report)
t1, t2, t3, t4, t5 = st.tabs(["Breakdown", "Features & evidence", "Guidelines", "Photos", "Alternatives & map"])
with t1:
    breakdown_tab(report)
with t2:
    features_tab(report)
with t3:
    guidelines_tab(report)
with t4:
    photos_tab(ss.location_id, report)
with t5:
    alternatives_tab(report)
sources_footer(report)
