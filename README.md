# AccessMap AI

Agentic RAG-based accessibility assessment and inclusive place recommendation
system for Pune, India. Type a place name; AccessMap AI finds it on
OpenStreetMap, collects evidence (map tags, web text, photos), analyses it with
specialised agents, scores seven wheelchair-accessibility categories, explains
the result with citations from India's *Harmonised Guidelines & Standards for
Universal Accessibility 2021*, and suggests more accessible places nearby.

## How it works

```
place name
  └─ Location Resolution   Nominatim (OSM) → the right object, category, coordinates
  └─ Web Evidence          OSM tags · web search snippets (ddgs) · Wikimedia Commons photos
  └─ Text Analysis         OSM tag rules + Gemini; every claim must quote its snippet
  └─ Image Analysis        Gemini vision; rejects photos that don't show the place
  └─ Evidence Fusion       weighted vote per feature → 7 category scores → 0-100 + confidence
  └─ RAG Verification      section-routed BM25 over the guidelines → cited explanations
  └─ Recommendation        PostGIS: same category nearby, higher score, with reasons
```

Design principle: **missing evidence is never treated as "inaccessible"**.
Categories without evidence stay at a neutral 50 with zero confidence, and the
report says so.

## Run it

Needs Python 3.10+, a PostgreSQL database with PostGIS + pgvector (we use Neon),
and a Gemini API key (free tier).

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
copy .env.example .env          # then fill in DATABASE_URL and GEMINI_API_KEY
python scripts/create_tables.py
uvicorn app.main:app            # API + docs at http://127.0.0.1:8000/docs
```

Frontend, in a second terminal:

```powershell
cd frontend
pip install -r requirements.txt
streamlit run app.py            # http://localhost:8501
```

## Useful scripts (run from `backend/`)

| Command | What it does |
|---|---|
| `python -m pytest -q` | full test suite (real database inside a rolled-back transaction; external services faked) |
| `python scripts/try_assessment.py --demo` | self-checking pipeline run on captured evidence (uses Gemini) |
| `python scripts/try_assessment.py "Ruby Hall Clinic Pune"` | real end-to-end assessment, stored in the database |
| `python scripts/try_evidence.py "<place>"` | what evidence each source finds for a place |
| `python scripts/try_images.py "<place>"` | what the vision model sees in the place's photos |
| `python scripts/preflight.py [--pin]` | check (and pin) the OSM objects of the 20 demo places |
| `python scripts/seed.py` / `seed_report.py` | assess all demo places (resumable) / summary table |
| `python scripts/build_guidelines.py` | rebuild `data/guidelines/hg2021_clauses.json` from the guidelines PDF (needs `pymupdf`) |

## Main API endpoints

- `POST /assess {"query": "...", "refresh": false}`: full report for a place name
- `GET /locations/{id}/assessment`: latest stored report
- `GET /locations/{id}/alternatives?radius_km=10&limit=3`: more accessible places nearby
- `GET /places?category=hospital`: stored places with their latest scores

## Data sources and licences

OpenStreetMap (ODbL), Wikimedia Commons (photos under their own free licences),
web search snippets (short quotes as evidence), and the Harmonised Guidelines &
Standards for Universal Accessibility in India 2021, Ministry of Housing and
Urban Affairs (the PDF is not redistributed in this repository; the extracted
clause index is used for citations).
