"""The plain-language "why this score" sentence (templates, no LLM). Shown at
the top of the place page and opens the PDF report."""


def summary_sentence(report) -> str:
    """The report's opening paragraph, by template (report: an AssessmentReport)."""
    s, loc = report.scoring, report.location
    feats = {f.feature: f for f in s.features}
    found = [feats[k].label.lower() for k in s.verified_features if k in feats]
    barriers = [feats[k].label.lower() for k in s.barrier_features if k in feats]
    absent = [feats[k].label.lower() for k in s.absent_features if k in feats]
    unverified = len(s.unverified_features)
    if s.evidence_level == "insufficient":
        head = (f"Too little evidence was found about {loc.name} for an accessibility score; the number shown is a "
                f"neutral placeholder, not a verdict.")
    else:
        head = (f"{loc.name} scores {s.overall_score:.0f} out of 100 for wheelchair accessibility, with "
                f"{s.evidence_level} evidence (confidence {s.confidence_score:.0f}%).")
    parts = [head]
    if found:
        parts.append("The evidence indicates " + ", ".join(found) + ".")
    if barriers:
        parts.append("Reported barriers: " + ", ".join(barriers) + ".")
    if absent:
        parts.append("Reported missing: " + ", ".join(absent) + ".")
    if unverified:
        parts.append(f"{unverified} of {len(s.features)} features could not be verified either way and should be "
                     f"checked on site.")
    return " ".join(parts)
