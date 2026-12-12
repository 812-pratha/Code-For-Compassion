"""
Deterministic three-bucket verdict aggregation for Mode B.

Buckets
-------
  supporting    = { Supported }
  partial       = { Partially supported, Overstated }
  contradicting = { Contradicted }
  relevant      = supporting + partial + contradicting
  (Cannot determine is excluded from relevant)

Rules
-----
  relevant < 3                       → Insufficient evidence
  supporting / relevant >= 0.7       → Mostly supported
  contradicting / relevant >= 0.7    → Mostly contradicted
  else                               → Mixed

Rationale for Overstated → partial bucket:
  An overstated paper backs a weaker version of the claim.
  Putting it in the opposing bucket would mislabel a "partly right" claim
  as contradicted, which is wrong.
"""
import re

SUPPORTING = {"Supported"}
PARTIAL = {"Partially supported", "Overstated"}
CONTRADICTING = {"Contradicted"}


def aggregate(verdicts: list[str]) -> tuple[str, str]:
    """
    Takes a list of per-paper verdict strings.
    Returns (aggregate_verdict, human-readable explanation).
    """
    supporting = sum(1 for v in verdicts if v in SUPPORTING)
    partial = sum(1 for v in verdicts if v in PARTIAL)
    contradicting = sum(1 for v in verdicts if v in CONTRADICTING)
    relevant = supporting + partial + contradicting

    if relevant < 3:
        cannot = sum(1 for v in verdicts if v == "Cannot determine")
        return (
            "Insufficient evidence",
            f"{relevant} relevant paper(s) found (minimum 3 needed). "
            f"{cannot} paper(s) could not be evaluated.",
        )

    if supporting / relevant >= 0.7:
        return (
            "Mostly supported",
            f"{supporting}/{relevant} relevant papers support the claim directly "
            f"({partial} partial/overstated, {contradicting} contradicting).",
        )

    if contradicting / relevant >= 0.7:
        return (
            "Mostly contradicted",
            f"{contradicting}/{relevant} relevant papers contradict the claim "
            f"({supporting} supporting, {partial} partial/overstated).",
        )

    return (
        "Mixed",
        f"Evidence is mixed: {supporting} supporting, {partial} partial/overstated, "
        f"{contradicting} contradicting out of {relevant} relevant papers.",
    )


def is_relevant_abstract(claim: str, abstract: str, min_overlap: int = 2) -> bool:
    """
    Cheap keyword-overlap pre-filter: returns False if fewer than min_overlap
    content words from the claim appear in the abstract.

    Prevents wasting judge LLM calls on clearly off-topic papers.
    Words shorter than 5 characters are skipped (they're usually stopwords).
    """
    claim_words = {
        w for w in re.sub(r"[^\w]", " ", claim.lower()).split() if len(w) >= 5
    }
    if not claim_words:
        return True  # can't filter without signal — let it through
    abstract_lower = abstract.lower()
    overlap = sum(1 for w in claim_words if w in abstract_lower)
    return overlap >= min_overlap


def infer_study_type(abstract: str) -> str:
    """
    Keyword-based study type inference from abstract text.
    Intentionally conservative: only specific multi-word phrases trigger named types
    to avoid false positives from common words like 'review' or 'trial'.
    Label as 'inferred from abstract' in the UI — not authoritative.
    """
    text = abstract.lower()

    if any(w in text for w in ["systematic review", "meta-analysis", "meta analysis"]):
        return "Systematic review / meta-analysis"
    if any(w in text for w in [
        "randomized controlled", "randomised controlled",
        "randomized trial", "randomised trial", " rct ",
    ]):
        return "RCT"
    if any(w in text for w in [
        "cohort study", "longitudinal study",
        "prospective study", "retrospective study",
    ]):
        return "Cohort study"
    if any(w in text for w in [
        "cross-sectional", "cross sectional",
        "questionnaire survey", "household survey",
    ]):
        return "Survey / cross-sectional"
    # Only specific phrases — 'review' alone is too broad
    if any(w in text for w in ["literature review", "narrative review", "scoping review"]):
        return "Review"
    if any(w in text for w in ["field trial", "controlled experiment", "experimental study"]):
        return "Experimental / trial"
    return "Observational / other"
