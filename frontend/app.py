"""
AccessMap AI — demo frontend (Streamlit).

A thin client: every number on screen comes from the FastAPI backend.

    # terminal 1 (backend/):   uvicorn app.main:app
    # terminal 2 (frontend/):  streamlit run app.py

Set ACCESSMAP_API if the backend is not on http://localhost:8000.
"""

import base64
import hashlib
import time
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
CATEGORY_ICONS: dict = {}   # no emoji icons in the UI

st.set_page_config(page_title="AccessMap AI · How accessible is it, really?", page_icon="♿", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Inter:wght@400;500;600;700&display=swap');
:root {
  --bg: #f5f3ef; --surface: #ffffff; --ink: #141414; --body: #3d3d3a; --muted: #77746e;
  --line: #e6e2da; --line-2: #d4cec2; --brand: #0e5e4f; --brand-2: #14806b; --brand-soft: #e6f0ec;
  --good: #1f8a4c; --mid: #c27a12; --bad: #c0392b; --none: #a8a49b;
  --serif: 'Fraunces', Georgia, serif; --sans: 'Inter', system-ui, -apple-system, sans-serif;
}
html { font-size: 17px; }
html, body, .stApp, .stMarkdown, button, input, textarea, select, [class*="css"] { font-family: var(--sans) !important; }
.stApp { background: var(--bg) !important; }
.block-container { padding-top: 0 !important; padding-bottom: 3rem; max-width: 1180px; }
h1, h2, h3, h4 { color: var(--ink); letter-spacing: -0.015em; }
.stMarkdown p { color: var(--body); }
.muted { color: var(--muted); font-size: .95rem; }
.serif { font-family: var(--serif) !important; }

/* not a Streamlit app: no chrome, no fade while the page updates */
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], .stAppDeployButton, section[data-testid="stSidebar"],
[data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"], [data-testid="InputInstructions"] { display: none !important; }
[data-stale="true"], [data-stale="true"] * { opacity: 1 !important; filter: none !important; transition: none !important; }
.stApp * { animation-duration: 0s; }
/* while the app is working: a thin moving bar at the top of the window */
.stApp[data-test-script-state="running"]::before { content: ""; position: fixed; top: 0; left: 0; height: 3px; width: 32%;
  z-index: 100000; background: linear-gradient(90deg, transparent, var(--brand-2), var(--brand)); border-radius: 0 3px 3px 0;
  animation: amload 1.05s ease-in-out infinite !important; }
@keyframes amload { 0% { transform: translateX(-100%); } 100% { transform: translateX(320%); } }
.pulse { animation-duration: 1s !important; }

/* controls */
.stButton > button, .stLinkButton > a, .stFormSubmitButton > button, [data-testid="stPopover"] > div > button {
  border-radius: 10px !important; border: 1px solid var(--line-2) !important; background: var(--surface) !important;
  color: var(--ink) !important; font-weight: 500 !important; box-shadow: none !important; min-height: 42px; }
.stButton > button:hover, .stLinkButton > a:hover, [data-testid="stPopover"] > div > button:hover {
  border-color: var(--ink) !important; }
.stButton > button[kind^="primary"], .stFormSubmitButton > button[kind^="primary"],
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--ink) !important; color: #fff !important; border-color: var(--ink) !important; }
.stButton > button[kind^="primary"]:hover, .stFormSubmitButton > button[kind^="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: #2b2b2b !important; }
.stButton > button p, .stLinkButton > a p, .stFormSubmitButton > button p { font-weight: 500 !important; }
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {
  border-radius: 10px !important; border: 1px solid var(--line-2) !important; background: var(--surface) !important; }
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {
  border-color: var(--ink) !important; box-shadow: none !important; }
*:focus-visible { outline: 2px solid var(--brand) !important; outline-offset: 2px; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--line); margin-top: 6px; }
.stTabs [data-baseweb="tab"] p { font-size: 1.02rem !important; font-weight: 500; letter-spacing: -.005em; }
.stTabs [data-baseweb="tab"]:hover { color: var(--ink) !important; }
.stTabs [aria-selected="true"] p { font-weight: 600; }
.stTabs [data-baseweb="tab"] { padding: 14px 4px; margin-right: 22px; font-weight: 500; color: var(--muted);
  background: transparent; }
.stTabs [aria-selected="true"] { color: var(--ink) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--ink) !important; height: 2px; }
.stTabs [data-baseweb="tab-border"] { display: none; }
[data-testid="stExpander"] details { border-radius: 12px; border: 1px solid var(--line); background: var(--surface); }
[data-testid="stFileUploaderDropzone"] { border-radius: 14px; border: 1px dashed var(--line-2); background: var(--surface); }
[data-testid="stAlert"] { border-radius: 12px; }
div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
.stCheckbox label p { font-size: .95rem; color: var(--muted) !important; }

/* navbar */
.st-key-navbar { position: sticky; top: 0; z-index: 1000; background: rgba(245,243,239,.92);
  backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px); border-bottom: 1px solid var(--line);
  margin: 0 0 8px; padding: 16px 0 14px; box-shadow: 0 0 0 100vmax rgba(245,243,239,.92); clip-path: inset(0 -100vmax); }
.st-key-navbar [data-testid="stHorizontalBlock"] { align-items: center; gap: .5rem; }
.st-key-navbar .stButton > button {
  border: none !important; background: transparent !important; color: var(--muted) !important; min-height: 38px;
  padding: 0 10px; }
.st-key-navbar .stButton > button p { font-size: 1.04rem; font-weight: 500; }
.st-key-navbar .stButton > button:hover { color: var(--ink) !important; }
.st-key-navbar .stButton > button[kind^="primary"], .st-key-navbar [data-testid="stBaseButton-primary"] {
  background: transparent !important; color: var(--ink) !important; border: none !important;
  box-shadow: inset 0 -2px 0 var(--ink) !important; border-radius: 0 !important; }
.st-key-navbar [data-baseweb="select"] > div { min-height: 38px; font-size: .9rem; }
.tick { display:inline-grid; place-items:center; width:18px; height:18px; border-radius:50%; font-size:.7rem; font-weight:700; color:#fff; background: var(--good); }
.tick.skip { background: var(--none); } .tick.bad { background: var(--bad); }
.brand { display: flex; align-items: center; gap: 11px; white-space: nowrap; }
.brand svg.mark { width: 40px; height: 40px; flex: none; display: block; box-shadow: 0 4px 12px -4px rgba(14,94,79,.55); border-radius: 11px; }
a.brand .ai { font-family: var(--sans); font-size: .72rem; font-weight: 700; letter-spacing: .08em; color: var(--brand) !important;
  background: var(--brand-soft); border: 1px solid #cfe3db; padding: 2px 7px; border-radius: 6px; margin-left: -3px; position: relative; top: -1px; }
.st-key-profilepick [data-testid="stPopover"] button, .st-key-a11ypick [data-testid="stPopover"] button {
  border: 1px solid var(--line-2) !important; background: var(--surface) !important; color: var(--ink) !important;
  border-radius: 10px !important; min-height: 42px; justify-content: space-between; box-shadow: 0 1px 2px rgba(20,20,20,.04); }
.st-key-profilepick [data-testid="stPopover"] button:hover, .st-key-a11ypick [data-testid="stPopover"] button:hover { border-color: var(--ink) !important; }
.st-key-profilepick [data-testid="stPopover"] button p, .st-key-a11ypick [data-testid="stPopover"] button p { font-size: .98rem !important; font-weight: 500; }
[data-testid="stPopoverBody"] { border-radius: 14px !important; border: 1px solid var(--line) !important; box-shadow: 0 18px 40px -12px rgba(20,20,20,.22) !important; padding: 18px 18px 10px !important; width: 360px !important; max-width: 92vw !important; }
.pp-head { font-family: var(--serif); font-weight: 600; font-size: 1.15rem; color: var(--ink); }
.pp-sub { color: var(--muted); font-size: .88rem; margin: 2px 0 10px; }
[data-testid="stPopoverBody"] [role="radiogroup"] label { padding: 8px 0; }
[data-testid="stPopoverBody"] [role="radiogroup"] label p { font-weight: 600; color: var(--ink); }
[data-testid="stPopoverBody"] [data-testid="stCaptionContainer"] p, [data-testid="stPopoverBody"] .stCaption { font-size: .84rem !important; color: var(--muted) !important; }
a.brand, a.brand * { color: var(--ink) !important; text-decoration: none !important; }
a.brand .mark { color: #fff !important; }
.brand .mark { color: #fff !important; width: 32px; height: 32px; border-radius: 8px; background: var(--brand); color: #fff;
  display: grid; place-items: center; font-family: var(--serif); font-weight: 700; font-size: 18px; }
.brand .word { font-family: var(--serif); font-weight: 600; font-size: 1.5rem; color: var(--ink); letter-spacing: -.01em; }
.st-key-navbar [data-testid="stMarkdownContainer"] p, .st-key-navbar .stMarkdown { margin: 0 !important; }
.st-key-navbar [data-testid="stElementContainer"] { margin: 0 !important; }
.st-key-navbar [data-testid="stPopover"] button { white-space: nowrap; padding: 0 12px !important; }
.st-key-navbar [data-testid="stPopover"] button p { white-space: nowrap; }
.st-key-navbar [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.navlabel { line-height: 42px; text-align: right; color: var(--muted); font-size: .92rem; white-space: nowrap; }

/* home */
.hero { text-align: center; padding: 72px 0 8px; }
.hero .eyebrow { font-size: .76rem; font-weight: 600; letter-spacing: .16em; text-transform: uppercase; color: var(--brand); }
.hero h1 { font-family: var(--serif) !important; font-weight: 600; font-size: 4.3rem; line-height: 1.02;
  letter-spacing: -.03em; margin: 18px 0 18px; color: var(--ink); }
.hero h1 em { font-style: italic; color: var(--brand); font-weight: 500; }
.hero p { font-size: 1.2rem; color: var(--muted); max-width: 600px; margin: 0 auto; line-height: 1.6; }
.st-key-herosearch { max-width: 680px; margin: 34px auto 0; }
.st-key-herosearch [data-testid="stForm"] { background: var(--surface); border: 1px solid var(--line-2) !important;
  border-radius: 16px; padding: 8px 8px 8px 10px; box-shadow: 0 12px 32px rgba(20,20,20,.06); }
.st-key-herosearch [data-testid="stForm"] [data-baseweb="input"] { border: none !important; background: transparent !important;
  min-height: 46px; }
.st-key-herosearch [data-testid="stForm"] input { font-size: 1.05rem; }
.st-key-herosearch [data-testid="stForm"] [data-testid="stHorizontalBlock"] { align-items: center; }
.st-key-herosearch .stFormSubmitButton > button { min-height: 46px; border-radius: 11px !important; }
.st-key-herosearch [data-testid="stForm"] [data-baseweb="input"] > div,
.st-key-herosearch [data-testid="stForm"] input { background: transparent !important; }
.st-key-herosearch .stCheckbox { margin: 12px 0 0 10px; }
.st-key-herosearch .stCheckbox label p { color: var(--muted) !important; font-size: .88rem; }
.try { text-align: center; margin: 26px 0 0; font-size: .95rem; color: var(--muted); line-height: 2.4; }
.try a { color: var(--ink) !important; text-decoration: none; border: 1px solid var(--line-2); border-radius: 999px;
  padding: 6px 14px; margin: 0 3px; background: var(--surface); white-space: nowrap; }
.try a:hover { border-color: var(--ink); }
.stats { display: grid; grid-template-columns: repeat(5, 1fr); background: var(--surface); border: 1px solid var(--line);
  border-radius: 18px; margin: 70px 0 0; }
.stats div { padding: 24px 16px; text-align: center; border-left: 1px solid var(--line); }
.stats div:first-child { border-left: none; }
.stats b { display: block; font-family: var(--serif); font-weight: 600; font-size: 2.2rem; color: var(--ink); line-height: 1.1; }
.stats span { font-size: .86rem; color: var(--muted); }
.section { margin: 84px 0 0; }
.section .kicker { font-size: .76rem; font-weight: 600; letter-spacing: .16em; text-transform: uppercase; color: var(--brand); }
.section h2 { font-family: var(--serif) !important; font-weight: 600; font-size: 2.3rem; margin: 10px 0 8px;
  letter-spacing: -.02em; }
.section .sub { color: var(--muted); max-width: 620px; margin-bottom: 30px; font-size: 1.02rem; line-height: 1.6; }
.features { display: grid; grid-template-columns: repeat(3, 1fr); border-top: 1px solid var(--line); }
.features > div { padding: 28px 28px 30px 0; border-bottom: 1px solid var(--line); }
.features .n { font-family: var(--serif); color: var(--brand); font-size: 1rem; font-weight: 600; }
.features b { display: block; font-size: 1.15rem; color: var(--ink); font-weight: 600; margin: 10px 0 8px; }
.features span { color: var(--muted); font-size: 1rem; line-height: 1.6; }
.flow2 { display: grid; grid-template-columns: repeat(6, 1fr); position: relative; }
.flow2:before { content: ""; position: absolute; top: 19px; left: 8%; right: 8%; height: 1px; background: var(--line-2); }
.flow2 > div { text-align: center; position: relative; padding: 0 8px; }
.flow2 .dot { width: 38px; height: 38px; border-radius: 50%; margin: 0 auto 14px; background: var(--surface);
  border: 1px solid var(--line-2); display: grid; place-items: center; font-family: var(--serif); font-weight: 600;
  color: var(--ink); }
.flow2 b { display: block; color: var(--ink); font-weight: 600; font-size: 1rem; }
.flow2 span { color: var(--muted); font-size: .88rem; line-height: 1.5; display: block; margin-top: 4px; }
.foot { margin: 90px 0 0; padding: 26px 0 0; border-top: 1px solid var(--line); display: flex;
  justify-content: space-between; color: var(--muted); font-size: .82rem; flex-wrap: wrap; gap: 10px; }
@media (max-width: 900px) { .features, .flow2 { grid-template-columns: 1fr 1fr; } .stats { grid-template-columns: 1fr 1fr; }
  .hero h1 { font-size: 2.6rem; } .flow2:before { display: none; } }

/* place page */
.crumbs { font-size: .92rem; color: var(--muted); margin: 26px 0 10px; }
.crumbs a { color: var(--muted) !important; text-decoration: none; }
.crumbs a:hover { color: var(--ink) !important; }
.ptitle { font-family: var(--serif); font-size: 2.9rem; font-weight: 600; line-height: 1.08; margin: 0 0 8px;
  color: var(--ink); letter-spacing: -.02em; }
.verdict { font-family: var(--serif); font-size: 1.55rem; font-weight: 600; margin: 18px 0 4px; letter-spacing: -.01em; }
.verdict.good { color: var(--good); } .verdict.mid { color: var(--mid); } .verdict.bad { color: var(--bad); } .verdict.none { color: var(--muted); }
.verdict span { color: var(--muted); font-family: var(--sans); font-size: 1rem; font-weight: 400; letter-spacing: 0; }
.glance { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 18px 0 10px; }
.glance > div { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 14px 16px; }
.glance h5 { margin: 0 0 8px !important; padding: 0 !important; font-size: .78rem !important; font-weight: 600; letter-spacing: .1em;
  text-transform: uppercase; color: var(--muted) !important; font-family: var(--sans) !important; }
.glance .it { display: flex; gap: 8px; align-items: flex-start; font-size: .95rem; color: var(--ink); padding: 3px 0; line-height: 1.4; }
.glance .it i { font-style: normal; flex: none; width: 18px; height: 18px; border-radius: 50%; display: grid; place-items: center;
  font-size: .68rem; font-weight: 700; color: #fff; margin-top: 2px; }
.glance .ok i { background: var(--good); } .glance .no i { background: var(--bad); } .glance .q i { background: var(--mid); }
.glance .un i { background: transparent; border: 1.5px dashed #c9c3b8; }
.glance .it.un { color: var(--muted); }
.glance .empty { color: var(--muted); font-size: .92rem; }
.basis { color: var(--muted); font-size: .88rem; margin-top: 4px; }
.basis b { color: var(--body); font-weight: 600; }
.cardnote { text-align: center; font-size: .85rem; border-radius: 10px; padding: 7px 10px; margin: 0 0 12px; }
.cardnote.low { background: #fbf3e4; color: #7a4d0b; } .cardnote.insufficient { background: #f1efea; color: var(--muted); }
.nextstep { display: flex; justify-content: space-between; align-items: center; gap: 16px; background: var(--brand-soft);
  border: 1px solid #cfe3db; border-radius: 14px; padding: 14px 18px; margin: 18px 0 4px; color: var(--ink); font-size: .98rem; }
.nextstep small { color: var(--brand); font-weight: 600; white-space: nowrap; }
.tabintro { color: var(--muted); font-size: .95rem; margin: 6px 0 14px; }
.src { display: inline-block; font-size: .72rem; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; color: var(--brand);
  background: var(--brand-soft); border-radius: 6px; padding: 1px 7px; margin-right: 6px; position: relative; top: -1px; }
details.more { margin-top: 8px; } details.more summary { cursor: pointer; color: var(--brand); font-size: .9rem; font-weight: 500; list-style: none; }
details.more summary::-webkit-details-marker { display: none; } details.more summary:before { content: "+ "; }
details.more[open] summary:before { content: "– "; }
.feature .head { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.feature .head b { font-size: 1.05rem; margin-right: 4px; }
@media (max-width: 800px) { .glance { grid-template-columns: 1fr; } }
.lede { font-size: 1.08rem; color: var(--body); line-height: 1.65; margin: 16px 0 6px; }
.st-key-scorecard { background: var(--surface); border: 1px solid var(--line); border-radius: 18px; padding: 18px 16px 8px; margin-top: 26px; }
.st-key-scorecard { box-sizing: border-box; }
.st-key-scorecard [data-testid="stTooltipHoverTarget"], .st-key-scorecard button, .st-key-scorecard [data-testid="stElementContainer"], .st-key-scorecard [data-testid="stElementContainer"] > div, .st-key-scorecard .stButton, .st-key-scorecard .stLinkButton,
.st-key-scorecard [data-testid="stHorizontalBlock"] { width: 100% !important; max-width: 100% !important; }
[data-testid="stAlertContentInfo"] { color: var(--body) !important; }
[data-testid="stAlert"] > div { border-radius: 12px; }
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) > div { background: var(--surface) !important; border: 1px solid var(--line); }
.st-key-scorecard .stButton > button, .st-key-scorecard .stLinkButton > a { padding-left: 6px; padding-right: 6px;
  white-space: nowrap; }
.st-key-scorecard .stButton > button p, .st-key-scorecard .stLinkButton > a p { font-size: .95rem; white-space: nowrap; }
.banner { border-radius: 12px; padding: 13px 16px; margin: 12px 0; font-size: .98rem; border: 1px solid; line-height: 1.55; }
.banner.info { background: #f4f7f9; border-color: #dde6ec; color: #2c4a5a; }
.banner.warn { background: #fbf6ea; border-color: #eedfb8; color: #6b4a0c; }
.banner.rec { background: var(--brand-soft); border-color: #c9ded7; color: #0e4a3f; }
.banner.grey { background: #f1efea; border-color: var(--line); color: var(--body); }
.page-sub { color: var(--muted); margin: 0 0 18px; }

/* shared pieces */
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 18px 20px; margin-bottom: 12px; }
.chip { display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: .82rem; font-weight: 500;
        margin: 2px 4px 2px 0; border: 1px solid transparent; }
.chip.good { background: #e5f3ea; color: #17673a; } .chip.bad { background: #f8e6e3; color: #8e2a1f; }
.chip.mid { background: #f8efdc; color: #7a4d0b; } .chip.none { background: #efede8; color: #5b5953; }
.chip.brand { background: var(--brand-soft); color: var(--brand); } .chip.outline { border-color: var(--line-2); color: var(--muted); background: var(--surface); }
.stat { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px; }
.stat .v { font-family: var(--serif); font-size: 1.5rem; font-weight: 600; color: var(--ink); line-height: 1.1; }
.stat .l { font-size: .76rem; color: var(--muted); text-transform: uppercase; letter-spacing: .08em; margin-top: 3px; }
.bar-row { display: grid; grid-template-columns: 230px 1fr 48px; align-items: center; gap: 16px; margin: 12px 0; }
.bar-label { font-size: 1rem; color: var(--ink); }
.bar-label small { color: var(--muted); display: block; font-size: .82rem; }
.bar { height: 8px; background: #eeebe5; border-radius: 999px; overflow: hidden; }
.bar > div { height: 100%; border-radius: 999px; }
.bar-val { font-family: var(--serif); font-weight: 600; text-align: right; color: var(--ink); font-size: 1.05rem; }
.feature { border-left: 3px solid var(--none); }
.feature.good { border-left-color: var(--good); } .feature.bad { border-left-color: var(--bad); }
.feature.mid { border-left-color: var(--mid); }
.ev { font-size: .95rem; color: var(--body); margin: 8px 0 0 2px; line-height: 1.55; }
.ev a { color: var(--brand); text-decoration: none; font-weight: 500; }
.quote { color: var(--body); font-style: italic; }
.flow { display: flex; flex-wrap: wrap; gap: 8px; align-items: stretch; }
.flow .step { flex: 1 1 150px; background: var(--surface); border: 1px solid var(--line); border-radius: 12px;
              padding: 10px 12px; font-size: .84rem; }
.flow .step b { display: block; color: var(--brand); margin-bottom: 3px; }
.live .live-step { display: grid; grid-template-columns: 28px 1fr; gap: 6px; padding: 9px 0;
                   border-top: 1px solid var(--line); font-size: .92rem; }
.live .live-step.running b { color: var(--brand); }
.live .st { display: flex; justify-content: center; padding-top: 4px; }
.live .live-step.waiting b, .live .live-step.waiting .muted { color: #b4afa5 !important; }
.ring { display: inline-block; width: 16px; height: 16px; border-radius: 50%; border: 1.5px dashed #c9c3b8; box-sizing: border-box; }
.live .pulse { margin-top: 3px; }
.card.live { max-width: 760px; margin: 22px auto 0 !important; }
.livehead { text-align: center; max-width: 760px; margin: 56px auto 4px; }
.livehead .kicker { font-size: .76rem; font-weight: 600; letter-spacing: .16em; text-transform: uppercase; color: var(--brand); }
.livehead h1 { font-family: var(--serif) !important; font-weight: 600; font-size: 2.6rem; margin: 10px 0 8px; padding: 0 !important; }
.livehead p { color: var(--muted); font-size: 1.05rem; margin: 0; }
.live .head { display: flex; justify-content: space-between; align-items: baseline; padding-bottom: 6px; }
.live .head b { font-size: 1.05rem; }
.pulse { display: inline-block; width: 11px; height: 11px; border-radius: 50%; background: var(--brand-2);
         animation: pulse 1s ease-in-out infinite; }
@keyframes pulse { 0%, 100% { opacity: .25; transform: scale(.8); } 50% { opacity: 1; transform: scale(1.1); } }
.cmp { width: 100%; border-collapse: collapse; font-size: .95rem; table-layout: fixed; }
.cmp th:first-child { width: 30%; }
.cmp th, .cmp td { padding: 10px; border-bottom: 1px solid var(--line); text-align: center; }
.cmp th:first-child, .cmp td:first-child { text-align: left; color: var(--ink); }
.cmp thead th { background: #f1efea; font-weight: 600; }
.cmp td.best { background: #edf6f1; font-weight: 600; }
.cmp .mini { height: 6px; background: #eeebe5; border-radius: 999px; overflow: hidden; margin-top: 5px; }
.cmp .mini > div { height: 100%; border-radius: 999px; }
</style>""", unsafe_allow_html=True)


if st.session_state.get("a11y"):
    st.markdown("""<style>
html, body, .stMarkdown, .stMarkdown p, .stMarkdown li, label, .stButton button { font-size: 1.14rem !important; }
:root { --muted: #1f2937; --line: #475569; --brand: #0b4f4a; --ink: #000000; }
.muted, .bar-label small, .ev, .quote { color: #111827 !important; }
.card, .stat { border: 2px solid #334155 !important; box-shadow: none !important; }
.chip { border: 1.5px solid #0f172a !important; font-size: .9rem !important; }
.chip.good { background: #bbf7d0 !important; color: #052e16 !important; }
.chip.bad { background: #fecaca !important; color: #450a0a !important; }
.chip.mid { background: #fde68a !important; color: #422006 !important; }
a, .ev a { text-decoration: underline !important; color: #0b4f4a !important; }
button:focus-visible, a:focus-visible, input:focus-visible, [role="tab"]:focus-visible
  { outline: 3px solid #f59e0b !important; outline-offset: 2px; }
.bar { height: 16px !important; border: 1px solid #334155; }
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


@st.cache_data(ttl=120, show_spinner=False)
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


@st.cache_data(ttl=900, show_spinner=False, max_entries=200)
def cached_get(path: str, version: str, **params):
    """A GET whose answer only changes when the assessment does (`version`)."""
    return call("GET", path, timeout=60, params=params)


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


BAND_COLOUR = {"good": "#1f8a4c", "mid": "#c27a12", "bad": "#c0392b", "none": "#a8a49b"}


def gauge(score: float, level: str, confidence: float) -> str:
    """An SVG ring: the score, coloured by band; grey when evidence is insufficient."""
    b = band(score, level)
    colour = BAND_COLOUR[b]
    r, c = 54, 2 * 3.14159 * 54
    filled = c * max(0.0, min(score, 100.0)) / 100
    label = "—" if score is None else f"{score:.0f}"
    return f"""
<div style="display:flex;flex-direction:column;align-items:center">
<svg width="150" height="150" viewBox="0 0 140 140">
  <circle cx="70" cy="70" r="{r}" fill="none" stroke="#eeebe5" stroke-width="10"/>
  <circle cx="70" cy="70" r="{r}" fill="none" stroke="{colour}" stroke-width="10" stroke-linecap="round"
          stroke-dasharray="{filled:.1f} {c:.1f}" transform="rotate(-90 70 70)"/>
  <text x="70" y="78" text-anchor="middle" font-family="Fraunces, Georgia, serif" font-size="42" font-weight="600" fill="#141414">{label}</text>
  <text x="70" y="98" text-anchor="middle" font-family="Inter, sans-serif" font-size="11" fill="#77746e">out of 100</text>
</svg>
<div class="muted">confidence {confidence:.0f}%</div></div>"""


PROFILE_ICONS = {"wheelchair": "Wheelchair", "walker": "Walker", "stroller": "Stroller"}


def for_profile(entity: dict, profile: str | None = None) -> tuple[float | None, float | None, str]:
    """(score, confidence, evidence level) of a scoring dict or place summary for a profile."""
    profile = profile or st.session_state.get("profile", "wheelchair")
    for p in entity.get("profiles") or []:
        if p["profile"] == profile:
            return p["score"], p["confidence"], p["evidence_level"]
    return entity.get("overall_score"), entity.get("confidence_score"), entity.get("evidence_level") or "insufficient"


def profile_value(p: dict) -> str:
    return "—" if p.get("score") is None else f"{p['score']:.0f}"


def score_text(entity: dict) -> str:
    score, _, level = for_profile(entity)
    return "—" if score is None or level == "insufficient" else f"{score:.0f}"


OFFLINE_MAP = os.environ.get("ACCESSMAP_OFFLINE_MAP") == "1"   # no map tiles (no internet): a plain SVG map


def place_map(points: list[dict], centre: tuple[float, float], zoom: float, height: int) -> None:
    """Points on a map (pydeck + CARTO tiles), or a tile-free SVG map when
    ACCESSMAP_OFFLINE_MAP=1 (an offline demo machine)."""
    if not OFFLINE_MAP:
        layer = pdk.Layer("ScatterplotLayer", data=points, get_position="[lon, lat]", get_fill_color="colour",
                          get_radius="r", radius_min_pixels=7, pickable=True, opacity=0.85)
        st.pydeck_chart(pdk.Deck(layers=[layer], map_provider="carto", map_style="light",
                                 initial_view_state=pdk.ViewState(latitude=centre[0], longitude=centre[1], zoom=zoom),
                                 tooltip={"text": "{name}\nscore {score}"}), height=height)
        return
    w = 1000
    lats, lons = [p["lat"] for p in points], [p["lon"] for p in points]
    span = max(max(lats) - min(lats), (max(lons) - min(lons)) * height / w, 0.01) * 1.25
    lat0, lon0 = (max(lats) + min(lats)) / 2, (max(lons) + min(lons)) / 2
    xy = lambda la, lo: (w / 2 + (lo - lon0) / span * height, height / 2 - (la - lat0) / span * height)
    grid = "".join(f"<line x1='{x}' y1='0' x2='{x}' y2='{height}' stroke='#e2e8f0'/>" for x in range(0, w, 50)) + \
        "".join(f"<line x1='0' y1='{y}' x2='{w}' y2='{y}' stroke='#e2e8f0'/>" for y in range(0, height, 50))
    dots = []
    for p in points:
        x, y = xy(p["lat"], p["lon"])
        c = "#%02x%02x%02x" % tuple(p["colour"])
        label = f"{esc(p['name'])} · {esc(p['score'])}" if len(points) <= 8 else esc(p["score"])
        dots.append(f"<circle cx='{x:.0f}' cy='{y:.0f}' r='9' fill='{c}' stroke='white' stroke-width='2.5'/>"
                    f"<text x='{x + 14:.0f}' y='{y + 5:.0f}' font-size='14' font-family='Inter, sans-serif' "
                    f"fill='#0f172a' font-weight='600'>{label}</text>")
    st.markdown(f"<div class='card' style='padding:0;overflow:hidden'><svg viewBox='0 0 {w} {height}' width='100%' "
                f"style='display:block;background:#f8fafc'>{grid}{''.join(dots)}</svg></div>", unsafe_allow_html=True)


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
ss.setdefault("a11y", False)            # high contrast + large text
if not ss.get("_from_url"):             # a link: ?place=<id> | ?page=photo|compare, &profile=<key>
    ss._from_url = True
    if st.query_params.get("place"):
        ss.location_id = st.query_params["place"]
    if st.query_params.get("page") in ("photo", "compare"):
        ss.page = st.query_params["page"]
    if st.query_params.get("profile"):
        ss.profile = st.query_params["profile"]


def set_params(**params):
    """The address bar always links to what is on screen (and the chosen profile)."""
    st.query_params.clear()
    for k, v in params.items():
        if v:
            st.query_params[k] = v
    if ss.get("profile", "wheelchair") != "wheelchair":
        st.query_params["profile"] = ss.profile


def href(**params) -> str:
    """A link to a page of the app (keeps the profile)."""
    if ss.get("profile", "wheelchair") != "wheelchair":
        params["profile"] = ss.profile
    return "?" + "&".join(f"{k}={v}" for k, v in params.items() if v) if params else "?"


def select(location_id: str | None):
    ss.live = None
    ss.location_id = location_id
    ss.report = None
    ss.page = "place"
    set_params(place=location_id)


def open_photo():
    ss.live = None
    ss.page = "photo"
    set_params(page="photo")
    st.rerun()


def open_compare(ids: list[str], replace: bool = False):
    """Go to the compare page with these places added (at most 3, newest kept)."""
    chosen = [] if replace else [i for i in ss.compare if i not in ids]
    ss.compare = (chosen + ids)[-3:]
    if len(ss.compare) == 1:                   # one place: start with its two best neighbours of the same kind
        first = next((p for p in assessed if p["location_id"] == ss.compare[0]), None)
        if first:
            same = [p["location_id"] for p in assessed if p["category"] == first["category"]
                    and p["location_id"] != first["location_id"] and p.get("evidence_level") != "insufficient"]
            ss.compare += same[:2]
    ss.compare_dirty = True
    ss.live = None
    ss.page = "compare"
    set_params(page="compare")
    st.rerun()


AGENT_ICONS = {"Location resolution": "📍", "Web evidence retrieval": "🌐", "Text analysis": "📝",
               "Image analysis": "📷", "User feedback": "👤", "Evidence fusion & scoring": "🧮",
               "Guideline RAG": "📘", "Recommendation": "🧭", "Stored assessment": "💾"}
AGENT_ORDER = ["Location resolution", "Web evidence retrieval", "Text analysis", "Image analysis", "User feedback",
               "Evidence fusion & scoring", "Guideline RAG", "Recommendation"]
WAITING_DETAIL = {"Location resolution": "finding the place on OpenStreetMap",
                  "Web evidence retrieval": "map tags, search results, web pages, photos",
                  "Text analysis": "fine-tuned DeBERTa model", "Image analysis": "CLIP scene check + YOLOv8",
                  "User feedback": "visitor reports", "Evidence fusion & scoring": "seven categories + confidence",
                  "Guideline RAG": "Harmonised Guidelines 2021", "Recommendation": "only if the score is below 60"}
STATUS_ICONS = {"running": "<span class='pulse'></span>", "ok": "<span class='tick ok'>✓</span>", "skipped": "<span class='tick skip'>–</span>", "failed": "<span class='tick bad'>!</span>"}


def timeline_html(title: str, job: dict) -> str:
    steps = list(job["steps"])
    seen = {st_["agent"] for st_ in steps}
    if job["status"] == "running" and "Stored assessment" not in seen:
        if not steps:
            steps.append({"agent": "Location resolution", "status": "running", "seconds": 0,
                          "detail": WAITING_DETAIL["Location resolution"]})
            seen.add("Location resolution")
        steps += [{"agent": a, "status": "waiting", "seconds": 0, "detail": WAITING_DETAIL[a]}
                  for a in AGENT_ORDER if a not in seen]
    if job["status"] == "failed":
        steps = [{**x, "status": "failed"} if x["status"] == "running" else x for x in steps]
    rows = []
    for step in steps:
        secs = "" if step["status"] in ("running", "waiting") else f"<span class='muted'>{step['seconds']:.1f} s</span>"
        icon = "<span class='ring'></span>" if step["status"] == "waiting" else STATUS_ICONS.get(step["status"], "•")
        rows.append(f"<div class='live-step {step['status']}'><div class='st'>{icon}"
                    f"</div><div><b>{esc(step['agent'])}</b> {secs}"
                    f"<div class='muted'>{esc(step['detail'])}</div></div></div>")
    state = {"running": "running…", "done": "done · opening the report…", "failed": "stopped"}[job["status"]]
    return (f"<div class='card live'><div class='head'><b>{esc(title)}</b>"
            f"<span class='muted'>{job['elapsed']:.0f} s · {state}</span></div>{''.join(rows)}</div>")


def start_live(start_path: str, title: str, **kw):
    """Start an assessment job and switch to the live page."""
    try:
        job_id = call("POST", start_path, **kw)["job_id"]
    except BackendError as e:
        st.error(str(e))
        return
    ss.live = {"id": job_id, "title": title, "started": time.time(), "finished": False, "error": None}
    st.rerun()


@st.fragment(run_every=1.0)
def live_progress():
    job = ss.get("live")
    if not job:
        return
    if job["error"]:
        st.error(job["error"])
        if st.button("Back", key="live_back"):
            ss.live = None
            st.rerun()
        return
    try:
        data = call("GET", f"/assess/jobs/{job['id']}")
    except BackendError as e:
        job["error"] = str(e)
        return
    st.markdown(timeline_html(job["title"], data), unsafe_allow_html=True)
    if data["status"] == "done":
        if not job["finished"]:          # one more tick so the finished timeline is seen
            job["finished"] = True
            return
        ss.live = None
        show(data["result"])
    elif data["status"] == "failed":
        job["error"] = data["error"] or "The assessment stopped."
    elif time.time() - job["started"] > ASSESS_TIMEOUT:
        job["error"] = "The assessment is taking too long; try again (finished steps are cached)."


def live_page():
    st.markdown("<div class='livehead'><div class='kicker'>Live assessment</div>"
                "<h1>The agents are working</h1><p>Each step appears as it runs. The report opens by itself when "
                "they finish, usually within one or two minutes.</p></div>", unsafe_allow_html=True)
    live_progress()


def show(report: dict | None):
    if report is None:
        return
    ss.location_id = report["location"]["location_id"]
    ss.report = report
    ss.page = "place"
    ss.places_token += 1
    set_params(place=ss.location_id)
    st.rerun()


def assess(query: str, refresh: bool = False):
    start_live("/assess/start", f"Assessing “{query.strip()}”", json={"query": query.strip(), "refresh": refresh})


# ── stored places ───────────────────────────────────────────────────
try:
    all_places = places(ss.places_token)
except BackendError as e:
    st.error(str(e))
    st.stop()
assessed = [p for p in all_places if p["overall_score"] is not None]
PROFILES = {p["key"]: p for p in profile_list()}
if ss.profile not in PROFILES:
    ss.profile = next(iter(PROFILES))

assessed.sort(key=lambda p: (for_profile(p)[2] == "insufficient", -(for_profile(p)[0] or 0), p["name"].lower()))


PROFILE_SHORT = {"wheelchair": "Wheelchair user", "walker": "Elderly / walker", "stroller": "Parent with stroller"}


def search_form(key: str, big: bool = False):
    """The search box: a place name, and whether to run every agent again."""
    with st.form(key, border=False, clear_on_submit=False):
        c1, c2 = st.columns([5, 1.15] if big else [3.2, 1], vertical_alignment="center")
        query = c1.text_input("Place", label_visibility="collapsed",
                              placeholder="Search any place in Pune: a hospital, mall, college, café…" if big
                              else "Any place in Pune…")
        go = c2.form_submit_button("Assess", type="primary", use_container_width=True)
    refresh = st.checkbox("Run every agent again with fresh evidence (1–2 min)", key=f"{key}_fresh",
                          help="Off: a place assessed recently opens instantly from the database. On: the agents "
                               "search the web again and you watch each one run. New places always run live.")
    return (query.strip(), refresh) if go and query.strip() else None


LOGO = ("<svg class='mark' viewBox='0 0 40 40' aria-hidden='true'><rect width='40' height='40' rx='11' fill='#0e5e4f'/>"
        "<path d='M20 8.5c-5.2 0-9.2 4-9.2 9.1 0 6.7 9.2 14.9 9.2 14.9s9.2-8.2 9.2-14.9c0-5.1-4-9.1-9.2-9.1z' "
        "fill='none' stroke='#fff' stroke-width='2.4' stroke-linejoin='round'/>"
        "<path d='M16.2 17.6l2.7 2.7 5-5.1' fill='none' stroke='#9fe0c9' stroke-width='2.6' stroke-linecap='round' "
        "stroke-linejoin='round'/></svg>")


def _profile_changed():
    set_params(place=ss.location_id if ss.page == "place" else None,
               page=ss.page if ss.page in ("photo", "compare") else None)


def navbar():
    with st.container(key="navbar"):
        c = st.columns([2.7, 0.9, 1.0, 1.2, 0.45, 0.8, 1.75, 0.6], vertical_alignment="center")
        c[0].markdown(f"<a class='brand' href='{href()}' target='_self' aria-label='AccessMap AI home'>{LOGO}"
                      "<span class='word'>AccessMap</span><span class='ai'>AI</span></a>", unsafe_allow_html=True)
        here = "home" if ss.page == "place" and ss.location_id is None else ss.page
        if c[1].button("Explore", type="primary" if here in ("home", "place") else "secondary",
                       use_container_width=True, key="nav_home"):
            select(None)
            st.rerun()
        if c[2].button("Compare", type="primary" if here == "compare" else "secondary",
                       use_container_width=True, key="nav_compare"):
            open_compare([ss.location_id] if ss.location_id else [])
        if c[3].button("Photo check", type="primary" if here == "photo" else "secondary",
                       use_container_width=True, key="nav_photo"):
            open_photo()
        c[5].markdown("<div class='navlabel'>Score for</div>", unsafe_allow_html=True)
        # a menu, not a selectbox: nothing to type into
        with c[6].container(key="profilepick"), st.popover(PROFILE_SHORT.get(ss.profile, "Profile"),
                                                           use_container_width=True):
            st.markdown("<div class='pp-head'>Score places for</div><div class='pp-sub'>Same evidence, weighted "
                        "for what this person needs.</div>", unsafe_allow_html=True)
            keys = list(PROFILES)
            st.radio("Score places for", keys, key="profile", label_visibility="collapsed",
                     format_func=lambda k: PROFILE_SHORT.get(k, PROFILES[k]["label"]),
                     captions=[PROFILES[k].get("description", "") for k in keys], on_change=_profile_changed)
        with c[7].container(key="a11ypick"), st.popover("Aa", help="Display options", use_container_width=True):
            st.markdown("<div class='pp-head'>Display</div>", unsafe_allow_html=True)
            st.toggle("High contrast & large text", key="a11y")


navbar()


# ── home page ───────────────────────────────────────────────────────────
def home():
    facts = model_facts() or {}
    rows = (facts.get("text_model") or {}).get("rows") or [{}]
    f1 = rows[-1].get("f1")
    ev = (facts.get("evaluation") or {}).get("features") or {}
    agree = f"{ev['agree'] / ev['verdicts']:.0%}" if ev.get("verdicts") else None
    examples = [p for p in assessed if p.get("evidence_level") not in (None, "insufficient")][:4]

    st.markdown("""<div class="hero"><div class="eyebrow">Accessibility intelligence for Pune</div>
<h1>How accessible is it, <em>really?</em></h1>
<p>Search any place. Eight AI agents gather evidence from maps, the web and photos, check it against India's
accessibility guidelines, and tell you what is there, what is missing, and where to go instead.</p></div>""",
                unsafe_allow_html=True)
    with st.container(key="herosearch"):
        asked = search_form("hero_search", big=True)
    if asked:
        assess(*asked)
    if examples:
        st.markdown("<div class='try'>Try &nbsp;"
                    + "".join(f"<a href='{href(place=p['location_id'])}' target='_self'>{esc(p['name'])}</a>"
                              for p in examples)
                    + f"<a href='{href(page='photo')}' target='_self'>Check a photo</a></div>", unsafe_allow_html=True)

    stats = [("8", "AI agents"), (f"{f1:.2f}" if isinstance(f1, (int, float)) else None, "text-model F1, unseen places"),
             (agree, "agreement with Google Maps"), ("294", "guideline clauses"), ("0", "LLMs used")]
    stats = [x for x in stats if x[0]]
    st.markdown(f"<div class='stats' style='grid-template-columns:repeat({len(stats)},1fr)'>"
                + "".join(f"<div><b>{v}</b><span>{esc(l)}</span></div>" for v, l in stats) + "</div>",
                unsafe_allow_html=True)

    st.markdown("""<div class="section"><div class="kicker">What you get</div><h2>Answers you can check</h2>
<div class="sub">Every place gets the same treatment, whether it was assessed last week or you type it for the
first time.</div><div class="features">
<div><div class="n">01</div><b>A score with a confidence</b><span>0–100 for seven categories, from entrance to
restroom. Missing evidence is never counted as "inaccessible": the app says what it could not verify.</span></div>
<div><div class="n">02</div><b>Evidence you can read</b><span>Every finding shows where it came from: a map tag,
the sentence our text model read, or the box our photo model drew.</span></div>
<div><div class="n">03</div><b>Checked against the guidelines</b><span>Each feature is tied to a clause of India's
Harmonised Guidelines 2021, quoted word for word.</span></div>
<div><div class="n">04</div><b>Better places nearby</b><span>When a place scores below 60, the recommendation agent
finds places of the same kind around it and explains why they are better.</span></div>
<div><div class="n">05</div><b>For different needs</b><span>Wheelchair users, elderly visitors and parents with
strollers each get a score weighted for what matters to them.</span></div>
<div><div class="n">06</div><b>What to fix</b><span>For owners: what to fix first, what the guideline requires, and
how many points each fix would add.</span></div></div></div>""", unsafe_allow_html=True)

    st.markdown("""<div class="section"><div class="kicker">How it works</div><h2>Eight agents, one pipeline</h2>
<div class="sub">A LangGraph runs the agents in order, with the three readers in parallel. No large language model
is used anywhere: every model is our own, trained and measured on Pune data.</div><div class="flow2">
<div><div class="dot">1</div><b>Location</b><span>Finds the exact place on OpenStreetMap</span></div>
<div><div class="dot">2</div><b>Evidence</b><span>Map tags, search results, web pages, official site, photos</span></div>
<div><div class="dot">3</div><b>Readers</b><span>Text model (DeBERTa) · photo model (YOLOv8 + CLIP) · visitor reports</span></div>
<div><div class="dot">4</div><b>Score</b><span>Fuses the findings into seven categories and a confidence</span></div>
<div><div class="dot">5</div><b>Guidelines</b><span>Hybrid retrieval quotes the matching clause</span></div>
<div><div class="dot">6</div><b>Recommend</b><span>Finds more accessible places nearby</span></div></div></div>
<div class="foot"><span>AccessMap AI · Pune</span><span>OpenStreetMap · Harmonised Guidelines 2021 (MoHUA) ·
no LLM</span></div>""", unsafe_allow_html=True)


# ── place page ──────────────────────────────────────────────────────────
FOR_WHOM = {"wheelchair": "for wheelchair users", "walker": "for elderly visitors and walker users",
            "stroller": "for parents with strollers"}
VERDICT = {"good": "Accessible", "mid": "Partly accessible", "bad": "Hard to access", "none": "Not enough evidence yet"}


def glance_html(features: list[dict]) -> str:
    """Three short lists: what is there, what is a problem, what nobody could confirm."""
    def item(kind, mark, text):
        return f"<div class='it {kind}'><i>{mark}</i><span>{esc(text)}</span></div>"
    ok, bad, unknown = [], [], []
    for f in features:
        pol, status = f["polarity"], f["status"]
        if pol == "benefit" and status == "detected":
            ok.append(item("ok", "✓", f["label"]))
        elif pol == "barrier" and status == "not_detected":
            ok.append(item("ok", "✓", f"No {f['label'].lower()}"))
        elif pol == "benefit" and status == "not_detected":
            bad.append(item("no", "✗", f"{f['label']}: missing"))
        elif pol == "barrier" and status == "detected":
            bad.append(item("no", "!", f["label"]))
        elif status == "uncertain":
            bad.append(item("q", "?", f"{f['label']}: sources disagree"))
        else:
            unknown.append(item("un", "", f["label"]))
    shown = unknown[:4]
    more = f"<div class='empty'>+ {len(unknown) - 4} more</div>" if len(unknown) > 4 else ""
    return ("<div class='glance'>"
            f"<div><h5>What's there</h5>{''.join(ok) or '<div class=empty>Nothing confirmed yet</div>'}</div>"
            f"<div><h5>Problems</h5>{''.join(bad) or '<div class=empty>None found</div>'}</div>"
            f"<div><h5>Check on site</h5>{''.join(shown) or '<div class=empty>Everything was checked</div>'}{more}</div>"
            "</div>")


def header(report):
    s, loc, ev = report["scoring"], report["location"], report["evidence"]
    score, confidence, plevel = for_profile(s)
    b = band(score, plevel)
    left, right = st.columns([2.55, 1.15], gap="large")
    with left:
        st.markdown(f"<div class='crumbs'><a href='{href()}' target='_self'>← Search another place</a></div>"
                    f"<div class='ptitle'>{esc(loc['name'])}</div>"
                    f"<div class='muted'>{esc(loc['category'].replace('_', ' ').capitalize())} · "
                    f"{esc(loc.get('address') or 'Pune')}</div>"
                    f"<div class='verdict {b}'>{VERDICT[b]} <span>{FOR_WHOM.get(ss.profile, '')}</span></div>",
                    unsafe_allow_html=True)
        st.markdown(glance_html([f for k in FEATURE_ORDER for f in s["features"] if f["feature"] == k]),
                    unsafe_allow_html=True)
        photos = report.get("photos") or []
        n_photos = sum(p["kept"] for p in photos) if report.get("photos") is not None else ev.get("image_count", 0)
        st.markdown(f"<div class='basis'>Based on <b>{ev.get('osm_tag_count', 0)}</b> map tag{'' if ev.get('osm_tag_count', 0) == 1 else 's'} · "
                    f"<b>{ev.get('sentences_read') or ev.get('snippet_count', 0)}</b> sentences · "
                    f"<b>{n_photos}</b> photos · <b>{len(report.get('explanations') or [])}</b> guideline clauses</div>", unsafe_allow_html=True)
    with right, st.container(key="scorecard"):
        st.markdown(gauge(score, plevel, confidence), unsafe_allow_html=True)
        others = " · ".join(f"<span title='{esc(p['label'])}'>{PROFILE_ICONS.get(p['profile'], '•')} "
                            f"<b>{profile_value(p)}</b></span>" for p in s.get("profiles") or [])
        st.markdown(f"<div style='text-align:center;margin:-4px 0 12px;font-size:.86rem;white-space:nowrap' "
                    f"class='muted'>{others}</div>",
                    unsafe_allow_html=True)
        note = {"low": "Low evidence: treat as a first indication",
                "insufficient": "Too little evidence: this number is provisional"}.get(plevel)
        if note:
            st.markdown(f"<div class='cardnote {plevel}'>{note}</div>", unsafe_allow_html=True)
        live = st.button("▶  Run all agents live", use_container_width=True, key="run_live", type="primary",
                         help="Collect fresh evidence and run every agent again, step by step (1–2 minutes)")
        b1, b2 = st.columns(2, gap="small")
        b1.link_button("PDF report", f"{API}/locations/{loc['location_id']}/report.pdf", use_container_width=True,
                       help="Download the accessibility report")
        if b2.button("Compare", use_container_width=True, key="to_compare", help="Compare with other places"):
            open_compare([loc["location_id"]])
        st.link_button("Directions in Google Maps ↗", "https://www.google.com/maps/dir/?api=1&destination="
                       f"{loc['latitude']},{loc['longitude']}", use_container_width=True)
    if live:
        start_live(f"/locations/{loc['location_id']}/assess/start", f"Re-assessing {loc['name']}",
                   params={"refresh": "true"})

    rec = report.get("recommendation") or {}
    alts = rec.get("alternatives") or []
    if rec.get("triggered") and alts:
        a = alts[0]
        others = f" and {len(alts) - 1} more" if len(alts) > 1 else ""
        st.markdown(f"<div class='nextstep'><span><b>Better option nearby:</b> {esc(a['name'])} scores "
                    f"<b>{a['overall_score']:.0f}</b>, {a['distance_km']:.1f} km away{others}.</span>"
                    f"<small>See the Nearby tab →</small></div>", unsafe_allow_html=True)


def intro(text: str):
    st.markdown(f"<div class='tabintro'>{text}</div>", unsafe_allow_html=True)


def overview_tab(report):
    if report.get("summary"):
        st.markdown(f"<div class='lede' style='margin:8px 0 18px'>{esc(report['summary'])}</div>",
                    unsafe_allow_html=True)
    intro("How each part of the visit scored, out of 100. Grey bars had no evidence: they count as a neutral 50, "
          "never as inaccessible.")
    s = report["scoring"]
    weights = PROFILES[ss.profile].get("weights") or {}
    rows = []
    for c in s["category_scores"]:
        b = band(c["score"]) if c["assessed"] else "none"
        fill = BAND_COLOUR[b]
        w = weights.get(c["category"], c["weight"])
        note = (f"{w:.0%} of the score" if w else "not counted for this profile") + \
               ("" if c["assessed"] else " · no evidence")
        rows.append(f"<div class='bar-row'><div class='bar-label'>{esc(c['label'] or c['category'])}"
                    f"<small>{note}</small></div><div class='bar'><div style='width:{c['score']:.0f}%;"
                    f"background:{fill};{'opacity:.45' if not c['assessed'] else ''}'></div></div>"
                    f"<div class='bar-val'>{c['score']:.0f}</div></div>")
    st.markdown("<div class='card'>" + "".join(rows) + "</div>", unsafe_allow_html=True)
    st.caption("The overall score is the weighted sum; the weights depend on the profile chosen in the top bar.")


STATUS = {
    ("benefit", "detected"): ("Present", "good"), ("benefit", "not_detected"): ("Missing", "bad"),
    ("barrier", "detected"): ("Barrier present", "bad"), ("barrier", "not_detected"): ("Not present", "good"),
}


def evidence_lines(feature, observations, limit=6):
    lines = []
    for o in sorted((o for o in observations if o["feature"] == feature), key=lambda o: -o["confidence"])[:limit]:
        verdict = "says yes" if o["status"] == "detected" else "says no"
        text = esc(o["evidence"] if len(o["evidence"]) <= 220 else o["evidence"][:217] + "…")
        if o["source"] == "text":
            url = o.get("source_url")
            where = (f" <a href='{esc(url)}' target='_blank'>{esc(urlsplit(url).netloc.removeprefix('www.'))} ↗</a>"
                     if url else " <span class='muted'>(search result)</span>")
            lines.append(f"<div class='ev'><span class='src'>Web text · {o['confidence']:.0%}</span>"
                         f"<span class='quote'>“{text}”</span>{where}</div>")
        elif o["source"] == "user":
            lines.append(f"<div class='ev'><span class='src'>Visitor</span>{verdict}: {text}</div>")
        elif o["source"] == "image":
            lines.append(f"<div class='ev'><span class='src'>Photo · {o['confidence']:.0%}</span>"
                         f"{esc(o['evidence'].split(' (')[0].removeprefix('yolo: '))}</div>")
        else:
            lines.append(f"<div class='ev'><span class='src'>Map tag</span><code>{text}</code></div>")
    return lines


def evidence_tab(report):
    feats = {f["feature"]: f for f in report["scoring"].get("features", [])}
    ordered = [feats[k] for k in FEATURE_ORDER if k in feats]
    intro("Every finding and where it came from. Each source is shown with the model's confidence; open "
          "a card to see all of them.")
    found = [f for f in ordered if f["status"] != "not_verified"]
    if not found:
        st.info("No evidence was found about any feature of this place.")
    for f in found:
        label, kind = STATUS.get((f["polarity"], f["status"]), ("Conflicting evidence", "mid"))
        sources = ", ".join(SOURCE_NAMES.get(x, x) for x in f.get("sources", []))
        prob = "" if f.get("probability") is None else f" · {f['probability']:.0%} likely present"
        lines = evidence_lines(f["feature"], report.get("observations", []))
        body = "".join(lines[:1])
        if len(lines) > 1:
            body += (f"<details class='more'><summary>{len(lines) - 1} more source{'s' if len(lines) > 2 else ''}"
                     f"</summary>{''.join(lines[1:])}</details>")
        st.markdown(f"<div class='card feature {kind}'><div class='head'><b>{esc(f['label'])}</b> {chip(label, kind)}"
                    f"<span class='muted'>from {esc(sources)}{prob}</span></div>{body}</div>", unsafe_allow_html=True)
    unverified = [f["label"] for f in ordered if f["status"] == "not_verified"]
    if unverified:
        st.markdown("<div class='muted' style='margin:14px 0'><b>Not verified</b> (no evidence either way; never "
                    "counted as absent): "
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


def fixes_tab(report):
    loc = report["location"]
    try:
        plan = cached_get(f"/locations/{loc['location_id']}/fixes", str(report.get("assessment_id")), profile=ss.profile)
    except BackendError as e:
        st.error(str(e))
        return
    if not plan["fixes"]:
        st.success("Nothing to fix: every feature is present or confirmed absent as a barrier.")
        return
    st.markdown(f"<div class='nextstep' style='margin-top:6px'><span><b>For the owner:</b> these fixes would raise the "
                f"score from <b>{plan['current_score']:.0f}</b> to about <b>{plan['potential_score']:.0f}</b> "
                f"{FOR_WHOM.get(ss.profile, '')}.</span><small>Biggest gain first</small></div>",
                unsafe_allow_html=True)
    kinds = {"barrier": "bad", "missing": "bad", "unclear": "mid", "unknown": "none"}
    for fx in plan["fixes"]:
        req = fx.get("requirement") or {}
        quote = (f"<details class='more'><summary>What the guideline says ({esc(req['clause'])})</summary>"
                 f"<div class='ev'><span class='quote'>“{esc(req['quote'])}”</span></div></details>") if req else ""
        gain = chip(f"+{fx['gain']:.0f} point{'' if round(fx['gain']) == 1 else 's'}", "good") if fx["gain"] >= 0.5 else chip("no score change", "outline")
        st.markdown(f"<div class='card feature {kinds[fx['problem']]}'><div class='head'><b>{esc(fx['label'])}</b>"
                    f"{chip(fx['problem_label'], kinds[fx['problem']])}{gain}</div>"
                    f"<div style='margin-top:6px'>{esc(fx['action'])}</div>{quote}</div>", unsafe_allow_html=True)
    st.caption("Each gain is computed by re-scoring the place with that fix confirmed. 'Not known' items have no "
               "evidence either way: check them on site first.")


BOX_COLOURS = {"ramp": (22, 163, 74), "stairs": (220, 38, 38), "handrail": (37, 99, 235), "lift": (147, 51, 234),
               "escalator": (100, 116, 139), "wheelchair_symbol": (14, 165, 233),
               "accessible_parking_sign": (234, 179, 8), "door": (249, 115, 22)}


@st.cache_data(ttl=3600, show_spinner=False, max_entries=100)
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
    intro("Photos of the place, with the boxes our photo model drew around ramps, stairs, lifts and signs.")
    kept = [p for p in photos if p["kept"]]
    rejected = [p for p in photos if not p["kept"]]
    st.markdown(f"<div class='muted'><b>{len(kept)}</b> photos analysed by our photo model (YOLOv8 fine-tuned on "
                f"accessibility datasets) after a CLIP scene check · <b>{len(rejected)}</b> rejected</div>",
                unsafe_allow_html=True)
    cols = st.columns(2)
    for i, p in enumerate(kept):
        found = ", ".join(f"{d['label'].replace('_', ' ')} {d['confidence']:.0%}" for d in p["detections"])
        caption = f"Photo {i + 1} · {p.get('scene') or 'photo'}" + (f" · {found}" if found else "")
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
    intro("What India's accessibility guidelines require for each feature, quoted word for word.")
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


@st.fragment
def nearby_tab(report):
    loc = report["location"]
    intro("Places of the same kind around this one, ranked for the profile chosen in the top bar.")
    version = f"{report.get('assessment_id')}-{ss.places_token}"
    try:
        for radius in (3, 5, 10, 20, 30):           # widen until there are a few to choose from
            data = cached_get(f"/locations/{loc['location_id']}/alternatives", version,
                              radius_km=radius, limit=5, profile=ss.profile)
            if len(data["alternatives"]) >= 3:
                break
    except BackendError as e:
        st.error(str(e))
        return
    alts, heading = data["alternatives"], f"More accessible places within {radius} km"
    if not alts:
        try:
            alts = cached_get(f"/locations/{loc['location_id']}/alternatives",
                              f"{report.get('assessment_id')}-{ss.places_token}", radius_km=radius, limit=5,
                              better_only="false", profile=ss.profile)["alternatives"]
        except BackendError:
            alts = []
        heading = f"Other assessed places of this kind within {radius} km (not more accessible by our evidence)"

    points = [{"name": loc["name"], "lat": loc["latitude"], "lon": loc["longitude"],
               "score": score_text(report["scoring"]), "colour": [220, 38, 38], "r": 150}]
    points += [{"name": a["name"], "lat": a["latitude"], "lon": a["longitude"],
                "score": score_text(a), "colour": [15, 118, 110], "r": 120} for a in alts]
    place_map(points, (loc["latitude"], loc["longitude"]), 12, 320)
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
        if c2.button("Compare", key=f"cmp_{a['location_id']}", use_container_width=True):
            open_compare([loc["location_id"], a["location_id"]], replace=True)

    with st.container(border=True):
        st.markdown(f"**Find more places nearby** <span class='muted'>— the discovery agent looks up every "
                    f"{esc(loc['category'].replace('_', ' '))} OpenStreetMap knows around this place, stores them and "
                    "assesses up to 3 new ones (about a minute each).</span>", unsafe_allow_html=True)
        d1, d2 = st.columns([2, 1])
        disc_radius = d1.select_slider("Look within", options=[1, 2, 3, 5], value=3,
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
    intro("How this result was produced: every agent, how long it took, and how well our models score on "
          "places they never saw.")
    if report.get("warnings"):
        with st.expander("Some steps did not complete (this result is not cached)"):
            for w in report["warnings"]:
                st.write("•", w)
    trace = report.get("trace") or []
    if trace:
        st.markdown("#### This assessment, step by step (LangGraph)")
        icons = {"ok": "✓", "skipped": "–", "failed": "!"}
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
    bench = facts.get("benchmark")
    if bench:
        st.markdown(f"#### What each agent adds — {bench['places']} benchmark places re-scored with more and more evidence")
        st.dataframe([{"Evidence used": a["step"], "Places with a score": f"{a['places_with_a_score']}/{a['places']}",
                       "Features settled per place": a["features_settled_per_place"],
                       "Mean confidence": f"{a['mean_confidence']}%",
                       "Scores moved": "-" if a["scores_moved"] is None else a["scores_moved"]}
                      for a in bench["ablation"]], hide_index=True, use_container_width=True)
        if bench.get("speed"):
            st.dataframe([{"Agent": x["agent"], "Median seconds": x["median_s"], "Max seconds": x["max_s"]}
                          for x in bench["speed"]], hide_index=True, use_container_width=True)
    with st.expander("What each source said for this place"):
        for source, status in (report["evidence"].get("sources") or {}).items():
            st.write(f"**{source}**: {status}")
    stamp = report.get("generated_at", "")[:16].replace("T", " ")
    st.caption(f"Assessed {stamp} UTC · pipeline {report.get('pipeline_version') or '-'} · no LLM is used anywhere.")



# ── compare page ────────────────────────────────────────────────────────
FEATURE_CELL = {
    ("benefit", "detected"): ("✓", "yes"), ("benefit", "not_detected"): ("✗", "missing"),
    ("barrier", "detected"): ("✗", "present"), ("barrier", "not_detected"): ("✓", "none"),
}


def feature_cell(f: dict) -> str:
    if f["status"] == "not_verified":
        return "<span class='muted'>· unknown</span>"
    if f["status"] == "uncertain":
        return "? conflicting"
    icon, word = FEATURE_CELL.get((f["polarity"], f["status"]), ("?", f["status"]))
    return f"{icon} {word}"


def distance_km(a: dict, b: dict) -> float:
    from math import asin, cos, radians, sin, sqrt
    la1, lo1, la2, lo2 = map(radians, (a["latitude"], a["longitude"], b["latitude"], b["longitude"]))
    h = sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * asin(sqrt(h))


def compare_page():
    st.markdown("<div class='ptitle'>Compare places</div><div class='page-sub'>Two or three "
                "places side by side, ranked for the profile chosen in the top bar.</div>", unsafe_allow_html=True)
    names = {p["location_id"]: p["name"] for p in sorted(assessed, key=lambda p: p["name"].lower())}
    # option order is alphabetical (not by score), so changing the profile keeps the widget and its picks
    if ss.pop("compare_dirty", False) or not ss.get("compare_pick"):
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
        st.markdown("<div class='card' style='border-left:3px solid var(--brand)'>" + " ".join(lines) + "</div>",
                    unsafe_allow_html=True)

    # headline cards
    cols = st.columns(len(reports))
    for col, ((score, conf, level), r) in zip(cols, scored):
        loc, s = r["location"], r["scoring"]
        with col:
            crown = (chip(f"best for {who}", "good") if loc["location_id"] == best_id and len(ranked) > 1
                     else "<span class='chip' style='visibility:hidden'>-</span>")
            st.markdown(f"<div class='card' style='text-align:center'><div class='muted'>"
                        f"{esc(loc['category'].replace('_', ' ').capitalize())}</div>"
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
    st.caption("✓ present (or barrier absent) · ✗ missing or barrier present · ? sources disagree · "
               "unknown = no evidence either way, never counted as absent. Switch the profile in the top bar to "
               "re-rank for a different visitor.")

# ── photo check page ────────────────────────────────────────────────────
def photo_page():
    st.markdown("<div class='ptitle'>Photo check</div>", unsafe_allow_html=True)
    st.markdown("<div class='muted' style='margin-bottom:12px'>Take or upload a photo of an entrance, ramp, staircase, lift or parking area. "
                "Our photo model checks it live (quality check → CLIP scene filter → YOLOv8 fine-tuned on "
                "accessibility datasets) and quotes what the guidelines require. The photo is not stored.</div>",
                unsafe_allow_html=True)
    how = st.radio("Photo", ["Upload a photo", "Use the camera"], horizontal=True, label_visibility="collapsed")
    file = (st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
            if how == "Upload a photo" else st.camera_input("Take a photo", label_visibility="collapsed"))
    if file is None:
        return
    data = file.getvalue()
    key = hashlib.sha1(data).hexdigest()
    if ss.get("photo_key") != key:
        with st.spinner("Running the photo model…"):
            try:
                ss.photo_result = call("POST", "/photo-check", timeout=120,
                                       json={"image_base64": base64.b64encode(data).decode()})
            except BackendError as e:
                st.error(str(e))
                return
        ss.photo_key = key
    res = ss.photo_result
    left, right = st.columns([1.3, 1])
    with left:
        try:
            st.image(with_boxes(data, res["detections"]), use_container_width=True)
        except Exception:
            st.image(data, use_container_width=True)
    with right:
        if not res["kept"]:
            st.warning(f"This photo cannot be used: {res['reason']}.")
            return
        st.markdown(chip(f"scene: {res.get('scene') or 'unknown'}", "outline")
                    + "".join(chip(f"{d['label'].replace('_', ' ')} {d['confidence']:.0%}", "brand")
                              for d in res["detections"]), unsafe_allow_html=True)
        if not res["findings"]:
            st.info("No accessibility feature recognised in this photo.")
        for f in res["findings"]:
            barrier = f["feature"] == "stairs" or (f["feature"] == "accessible_entrance" and not f["detected"])
            kind = "bad" if barrier else "good"
            word = "seen" if f["detected"] else "not step-free"
            req = f.get("requirement") or {}
            quote = (f"<div class='ev'><b>Guideline {esc(req['clause'])}:</b> <span class='quote'>"
                     f"“{esc(req['quote'])}”</span></div>") if req else ""
            st.markdown(f"<div class='card feature {kind}'><b>{esc(f['label'])}</b> {chip(word, kind)}"
                        f"<span class='muted'>{esc(f['what'])} · {f['confidence']:.0%}</span>{quote}</div>",
                        unsafe_allow_html=True)
    if res["findings"] and assessed:
        names = {p["location_id"]: p["name"] for p in sorted(assessed, key=lambda p: p["name"].lower())}
        default = list(names).index(ss.location_id) + 1 if ss.location_id in names else 0
        with st.container(border=True):
            st.markdown("**Is this a photo of a place in AccessMap?** <span class='muted'>Its findings are added as a "
                        "visitor report and the place is re-scored at once.</span>", unsafe_allow_html=True)
            c1, c2 = st.columns([2, 1])
            target = c1.selectbox("Place", [None] + list(names), index=default, label_visibility="collapsed",
                                  format_func=lambda i: "Choose the place…" if i is None else names[i])
            if c2.button("Add as evidence", type="primary", use_container_width=True, disabled=target is None):
                try:
                    out = call("POST", "/photo-check", timeout=120, json={
                        "image_base64": base64.b64encode(data).decode(), "location_id": target,
                        "add_as_evidence": True})
                except BackendError as e:
                    st.error(str(e))
                else:
                    new = out["assessment"]["scoring"]["overall_score"]
                    st.success(f"Added to {out['added_to']}: the place now scores {new:.0f}.")
                    ss.places_token += 1
                    ss.report = None


# ── page ────────────────────────────────────────────────────────────────
if ss.get("live"):
    live_page()
    st.stop()
if ss.page == "photo":
    photo_page()
    st.stop()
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
            start_live(f"/locations/{ss.location_id}/assess/start", "Assessing this place",
                       params={"refresh": "false"})
        st.stop()
    ss.report = report

header(report)
tabs = st.tabs(["Overview", "Evidence", "What to fix", "Photos", "Guidelines", "Nearby", "How it works"])
with tabs[0]:
    overview_tab(report)
with tabs[1]:
    evidence_tab(report)
with tabs[2]:
    fixes_tab(report)
with tabs[3]:
    photos_tab(report)
with tabs[4]:
    guidelines_tab(report)
with tabs[5]:
    nearby_tab(report)
with tabs[6]:
    how_tab(report)
