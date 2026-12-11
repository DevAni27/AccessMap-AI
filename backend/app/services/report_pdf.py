"""
Report Generation (agent 8): a stored assessment -> a downloadable PDF.

Built from templates (reportlab), no LLM: every sentence is either a fixed
phrase or a value from the assessment, every quote is the source's own
text with its link, every guideline quote is the clause's own wording.

Contents: place, score and confidence, a one-paragraph summary, category
scores, features found / barriers / missing / conflicting / not verified,
the evidence behind each feature (with links), guideline explanations,
photos analysed, more accessible places nearby, the agent timeline, and
what the assessment cannot tell.
"""

import io
import os
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.features import FEATURES
from app.schemas import AssessmentReport, PlaceSummary
from app.services.summary import summary_sentence  # noqa: F401  (re-exported: the PDF opens with it)

BRAND = colors.HexColor("#0f766e")
INK = colors.HexColor("#0f172a")
MUTED = colors.HexColor("#64748b")
LINE = colors.HexColor("#e2e8f0")
BAND = {"good": colors.HexColor("#16a34a"), "mid": colors.HexColor("#d97706"),
        "bad": colors.HexColor("#dc2626"), "none": colors.HexColor("#94a3b8")}
SOURCE_NAMES = {"osm": "OpenStreetMap", "text": "Web text", "image": "Photo", "user": "Visitor report"}
FEATURE_ORDER = list(FEATURES)

_FONT = None


def _font() -> tuple[str, str]:
    """A Unicode font (DejaVu Sans from matplotlib, installed with the ML stack),
    so quotes, dashes and ₹ print; Helvetica if it is not there."""
    global _FONT
    if _FONT is None:
        try:
            import matplotlib
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.ttfonts import TTFont
            base = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
            pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(base, "DejaVuSans.ttf")))
            pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(base, "DejaVuSans-Bold.ttf")))
            _FONT = ("DejaVu", "DejaVu-Bold")
        except Exception:
            _FONT = ("Helvetica", "Helvetica-Bold")
    return _FONT


def band(score: float | None, level: str | None = None) -> str:
    if score is None or level == "insufficient":
        return "none"
    return "good" if score >= 65 else "mid" if score >= 55 else "bad"


def e(text) -> str:
    return escape(str(text or ""))


def build_pdf(report: AssessmentReport, alternatives: list[PlaceSummary] | None = None) -> bytes:
    font, bold = _font()
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName=font, fontSize=9.5, leading=13, textColor=INK)
    small = ParagraphStyle("s", parent=body, fontSize=8.3, leading=11, textColor=MUTED)
    h1 = ParagraphStyle("h1", parent=body, fontName=bold, fontSize=19, leading=23, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=body, fontName=bold, fontSize=12.5, leading=16, spaceBefore=10, spaceAfter=4,
                        textColor=BRAND)
    h3 = ParagraphStyle("h3", parent=body, fontName=bold, fontSize=10, leading=13, spaceBefore=4)
    big = ParagraphStyle("big", parent=body, fontName=bold, fontSize=30, leading=32, alignment=TA_CENTER)
    centre = ParagraphStyle("c", parent=small, alignment=TA_CENTER)

    s, loc, ev = report.scoring, report.location, report.evidence
    b = band(s.overall_score, s.evidence_level)
    story = []

    story.append(Paragraph("AccessMap AI · Accessibility report", ParagraphStyle("k", parent=small, textColor=BRAND,
                                                                                 fontName=bold)))
    story.append(Paragraph(e(loc.name), h1))
    story.append(Paragraph(f"{e(loc.category.replace('_', ' ').title())} · {e(loc.address)}", small))
    story.append(Spacer(1, 8))

    score_text = "—" if b == "none" else f"{s.overall_score:.0f}"
    score_cell = [Paragraph(f"<font color='{BAND[b].hexval()}'>{score_text}</font>", big),
                  Paragraph("out of 100", centre),
                  Paragraph(f"confidence {s.confidence_score:.0f}% · {e(s.evidence_level)} evidence", centre)]
    stats = (f"<b>{ev.osm_tag_count}</b> map tags · <b>{ev.sentences_read or ev.snippet_count}</b> sentences read · "
             f"<b>{sum(p.kept for p in report.photos)}</b> photos analysed · "
             f"<b>{len(report.explanations)}</b> guideline clauses")
    t = Table([[score_cell, [Paragraph(e(summary_sentence(report)), body), Spacer(1, 4), Paragraph(stats, small)]]],
              colWidths=[45 * mm, 125 * mm])
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#f8fafc")),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story.append(t)

    # the same evidence, weighted for different mobility needs
    if s.profiles and b != "none":
        cells = []
        for p in s.profiles:
            pb = band(p.score, p.evidence_level)
            value = "—" if pb == "none" else f"{p.score:.0f}"
            cells.append(Paragraph(f"{e(p.label)}<br/><font size='14' color='{BAND[pb].hexval()}'><b>{value}</b></font>"
                                   f"<font color='{MUTED.hexval()}'> / 100</font>", ParagraphStyle("p", parent=centre, leading=18)))
        pt = Table([cells], colWidths=[170 * mm / len(cells)] * len(cells))
        pt.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.4, LINE), ("INNERGRID", (0, 0), (-1, -1), 0.4, LINE),
                                ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
        story.append(Spacer(1, 6))
        story.append(Paragraph("The same evidence weighted for different mobility needs (personal profiles):", small))
        story.append(Spacer(1, 3))
        story.append(pt)

    # categories
    story.append(Paragraph("Category scores", h2))
    rows = [[Paragraph("<b>Category</b>", small), Paragraph("<b>Weight</b>", small), Paragraph("<b>Score</b>", small),
             Paragraph("<b>Evidence</b>", small)]]
    for c in s.category_scores:
        rows.append([Paragraph(e(c.label or c.category), body), Paragraph(f"{c.weight:.0%}", body),
                     Paragraph(f"<font color='{BAND[band(c.score) if c.assessed else 'none'].hexval()}'><b>{c.score:.0f}</b>"
                               f"</font>", body),
                     Paragraph("assessed" if c.assessed else "none (neutral 50)", small)])
    ct = Table(rows, colWidths=[80 * mm, 22 * mm, 22 * mm, 46 * mm], repeatRows=1)
    ct.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9"))]))
    story.append(ct)

    # what to fix (owner's plan): the top items, with the score they add
    try:
        from app.services.fixes import improvement_plan
        plan = improvement_plan(report)
    except Exception:
        plan = None
    if plan and plan.fixes and b != "none":
        story.append(Paragraph("What to fix first", h2))
        story.append(Paragraph(f"Fixing everything below would raise the wheelchair score from "
                               f"{plan.current_score:.0f} to about {plan.potential_score:.0f}. Gains are computed by "
                               f"re-scoring the place with the fix confirmed.", small))
        rows = [[Paragraph("<b>Fix</b>", small), Paragraph("<b>Why</b>", small), Paragraph("<b>+ points</b>", small)]]
        for fx in plan.fixes[:6]:
            req = fx.requirement or {}
            why = e(fx.problem_label) + (f"<br/><font color='{MUTED.hexval()}'>Guideline {e(req.get('clause'))}: "
                                          f"“{e(req.get('quote'))}”</font>" if req else "")
            rows.append([Paragraph(f"<b>{e(fx.label)}</b><br/>{e(fx.action)}", body), Paragraph(why, small),
                         Paragraph(f"+{fx.gain:.0f}", body)])
        ft = Table(rows, colWidths=[70 * mm, 82 * mm, 18 * mm], repeatRows=1)
        ft.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9"))]))
        story.append(ft)

    # features
    feats = {f.feature: f for f in s.features}
    groups = [("Found", [k for k in FEATURE_ORDER if k in s.verified_features]),
              ("Barriers", [k for k in FEATURE_ORDER if k in s.barrier_features]),
              ("Missing", [k for k in FEATURE_ORDER if k in s.absent_features]),
              ("Conflicting evidence", [k for k in FEATURE_ORDER if feats.get(k) and feats[k].status == "uncertain"]),
              ("Not verified", [k for k in FEATURE_ORDER if feats.get(k) and feats[k].status == "not_verified"])]
    story.append(Paragraph("Features", h2))
    for title, keys in groups:
        if keys:
            story.append(Paragraph(f"<b>{title}:</b> " + ", ".join(e(feats[k].label) for k in keys), body))

    # evidence
    story.append(Paragraph("Evidence behind each feature", h2))
    by_feature: dict[str, list] = {}
    for o in report.observations:
        by_feature.setdefault(o.feature, []).append(o)
    any_evidence = False
    for k in FEATURE_ORDER:
        items = sorted(by_feature.get(k, []), key=lambda o: -o.confidence)[:4]
        if not items:
            continue
        any_evidence = True
        block = [Paragraph(e(feats[k].label if k in feats else k), h3)]
        for o in items:
            verdict = "yes" if o.status == "detected" else "no"
            text = o.evidence if len(o.evidence) <= 300 else o.evidence[:297] + "…"
            link = (f" — <link href='{e(o.source_url)}' color='#0f766e'>{e(o.source_url[:70])}</link>"
                    if o.source_url else "")
            block.append(Paragraph(f"• <b>{SOURCE_NAMES.get(o.source, o.source)}: {verdict}</b> "
                                   f"({o.confidence:.0%}) “{e(text)}”{link}", small))
        story.append(KeepTogether(block))
    if not any_evidence:
        story.append(Paragraph("No evidence was found about any feature.", body))

    # guidelines
    if report.explanations:
        story.append(Paragraph("What the guidelines say", h2))
        story.append(Paragraph("Harmonised Guidelines &amp; Standards for Universal Accessibility in India 2021 "
                               "(MoHUA). Requirements are quoted word for word.", small))
        for x in report.explanations:
            label = feats[x.feature].label if x.feature in feats else x.feature
            cites = ", ".join(c.clause for c in x.citations)
            story.append(KeepTogether([Paragraph(f"{e(label)} <font color='#64748b'>(clauses {e(cites)})</font>", h3),
                                       Paragraph(e(x.explanation), body)]))

    # photos
    if report.photos:
        kept = [p for p in report.photos if p.kept]
        story.append(Paragraph("Photos", h2))
        story.append(Paragraph(f"{len(kept)} photos analysed by the photo model (YOLOv8, after a CLIP scene check); "
                               f"{len(report.photos) - len(kept)} rejected.", body))
        for i, p in enumerate(kept, start=1):
            found = ", ".join(f"{d.label.replace('_', ' ')} {d.confidence:.0%}" for d in p.detections) or "nothing found"
            story.append(Paragraph(f"Photo {i} ({e(p.scene or 'scene unknown')}): {e(found)} — "
                                   f"<link href='{e(p.url)}' color='#0f766e'>{e(p.url.rsplit('/', 1)[-1][:60])}</link>",
                                   small))

    # alternatives
    story.append(Paragraph("More accessible places nearby", h2))
    if alternatives:
        for a in alternatives:
            reasons = "; ".join(getattr(a, "reasons", []) or [])
            story.append(Paragraph(f"<b>{e(a.name)}</b> — {a.overall_score:.0f}/100 "
                                   f"({e(a.evidence_level)} evidence). {e(reasons)}", body))
    else:
        rec = report.recommendation
        story.append(Paragraph(e(rec.reason) + "." if rec and not rec.triggered else
                               "No more accessible place of this kind with enough evidence was found nearby.", body))

    # how
    if report.trace:
        story.append(Paragraph("How this assessment was made", h2))
        for step in report.trace:
            story.append(Paragraph(f"<b>{e(step.agent)}</b> ({e(step.status)}, {step.seconds:.1f} s) — "
                                   f"{e(step.detail)}", small))
    story.append(Spacer(1, 8))
    story.append(Paragraph("This is an estimated assessment from public online evidence (map data, web text, photos) "
                           "read by machine-learning models, not an official accessibility certification. Our sources "
                           "cannot measure dimensions such as ramp gradients or door widths: check them on site.", small))

    buf = io.BytesIO()
    stamp = report.generated_at.strftime("%d %b %Y %H:%M UTC") if isinstance(report.generated_at, datetime) else ""

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(font, 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 10 * mm, f"AccessMap AI · {loc.name} · assessed {stamp} · "
                                           f"pipeline {report.pipeline_version or '-'}")
        canvas.drawRightString(192 * mm, 10 * mm, f"page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=18 * mm, title=f"Accessibility report: {loc.name}", author="AccessMap AI")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
