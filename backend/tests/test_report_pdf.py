"""Report Generation: the PDF is built from the assessment by templates."""

import pytest

from app.agents.contracts import EvidenceSentence, LocationResolutionOutput, OSMTag
from app.schemas import PlaceSummary
from app.services import assessment as svc
from app.services import report_pdf as rp
from tests.test_orchestrator import BAD, GOOD, agents, loc  # noqa: F401  (fixture)


def report(agents, text=GOOD):
    agents["text"] = text
    return svc.run_pipeline(loc(), [OSMTag(key="wheelchair", value="yes")], [], ["s"])


def pdf_text(data: bytes) -> str:
    from pypdf import PdfReader
    import io
    return " ".join(p.extract_text() for p in PdfReader(io.BytesIO(data)).pages)


def test_the_summary_is_built_from_the_assessment(agents):
    r = report(agents)
    text = rp.summary_sentence(r)
    assert text.startswith(f"Graph Place scores {r.scoring.overall_score:.0f} out of 100")
    assert "The evidence indicates" in text and "ramp" in text


def test_insufficient_evidence_is_never_presented_as_a_score(agents):
    r = report(agents, text=[])
    r.scoring.evidence_level = "insufficient"
    assert rp.summary_sentence(r).startswith("Too little evidence was found about Graph Place")


def test_a_pdf_is_produced_with_every_section(agents):
    pytest.importorskip("pypdf")
    r = report(agents, text=BAD)
    alt = PlaceSummary(location_id="l2", name="Better Hospital", category="hospital", latitude=18.5, longitude=73.8,
                       overall_score=80, evidence_level="moderate")
    data = rp.build_pdf(r, [alt])
    assert data[:4] == b"%PDF" and len(data) > 3000
    text = pdf_text(data)
    for part in ("Accessibility report", "Graph Place", "Category scores", "Features", "Evidence behind each feature",
                 "More accessible places nearby", "Better Hospital", "How this assessment was made",
                 "not an official accessibility certification"):
        assert part in text, part


def test_the_pdf_shows_the_score_for_every_profile(agents):
    pytest.importorskip("pypdf")
    r = report(agents)
    assert r.evidence.osm_tag_count >= 0 and r.scoring.evidence_level != "insufficient"
    text = pdf_text(rp.build_pdf(r))
    assert "different mobility needs" in text
    for p in r.scoring.profiles:
        assert p.label in text
    r.scoring.evidence_level = "insufficient"            # no score -> no profile table either
    assert "different mobility needs" not in pdf_text(rp.build_pdf(r))


def test_the_report_endpoint_downloads_the_latest_assessment(client, db, monkeypatch, agents):
    from app.agents.contracts import WebEvidenceOutput
    from app.services import evidence as evidence_service, location_store
    monkeypatch.setattr(location_store, "resolve_location", lambda inp: LocationResolutionOutput(
        location_id="loc_pdfapi0001", name="Pdf Place", category="TEST-recommend", latitude=18.53, longitude=73.85,
        address="Pune", osm_ref="TEST-PDF-API"))
    monkeypatch.setattr(evidence_service, "fetch_web_evidence", lambda inp: WebEvidenceOutput(
        location_id=inp.location_id, osm_tags=[], image_urls=[], text_snippets=["x"], source_status={"osm": "ok"}))
    body = client.post("/assess", json={"query": "pdf place"}).json()
    r = client.get(f"/locations/{body['location']['location_id']}/report.pdf")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert 'filename="AccessMap-Pdf-Place.pdf"' in r.headers["content-disposition"] and r.content[:4] == b"%PDF"
    assert client.get("/locations/loc_nope/report.pdf").status_code == 404
