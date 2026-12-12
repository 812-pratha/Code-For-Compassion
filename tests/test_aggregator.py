"""Unit tests for aggregator.py — no network, no LLM."""
from aggregator import aggregate, infer_study_type


# ---------------------------------------------------------------------------
# aggregate() — boundary tests
# ---------------------------------------------------------------------------

def test_exactly_3_relevant_mixed():
    # 2 supporting + 1 contradicting = 3 relevant; 2/3 = 0.67 → Mixed
    verdict, _ = aggregate(["Supported", "Supported", "Contradicted"])
    assert verdict == "Mixed"


def test_exactly_07_supporting_boundary():
    # 7 supporting + 3 contradicting = 10 relevant; 7/10 = 0.7 → Mostly supported
    verdicts = ["Supported"] * 7 + ["Contradicted"] * 3
    verdict, _ = aggregate(verdicts)
    assert verdict == "Mostly supported"


def test_just_below_07_supporting():
    # 6 supporting + 4 contradicting = 10 relevant; 6/10 = 0.6 → Mixed
    verdicts = ["Supported"] * 6 + ["Contradicted"] * 4
    verdict, _ = aggregate(verdicts)
    assert verdict == "Mixed"


def test_exactly_07_contradicting_boundary():
    # 3 supporting + 7 contradicting = 10 relevant; 7/10 = 0.7 → Mostly contradicted
    verdicts = ["Supported"] * 3 + ["Contradicted"] * 7
    verdict, _ = aggregate(verdicts)
    assert verdict == "Mostly contradicted"


def test_just_below_07_contradicting():
    # 4 supporting + 6 contradicting = 10 relevant; 6/10 = 0.6 → Mixed
    verdicts = ["Supported"] * 4 + ["Contradicted"] * 6
    verdict, _ = aggregate(verdicts)
    assert verdict == "Mixed"


def test_all_cannot_determine_is_insufficient():
    verdict, _ = aggregate(["Cannot determine"] * 10)
    assert verdict == "Insufficient evidence"


def test_all_partial_is_mixed():
    # supporting=0 → 0/5=0.0; contradicting=0 → 0/5=0.0 → Mixed
    verdicts = ["Partially supported"] * 3 + ["Overstated"] * 2
    verdict, _ = aggregate(verdicts)
    assert verdict == "Mixed"


def test_overstated_does_not_push_toward_contradicted():
    # Key bug fix test: Overstated papers should NOT inflate the contradicting ratio.
    # 3 Overstated (partial bucket) + 1 Supported + 1 Contradicted = 5 relevant
    # contradicting/relevant = 1/5 = 0.2 → Mixed (not Mostly contradicted)
    verdicts = ["Overstated"] * 3 + ["Supported"] + ["Contradicted"]
    verdict, _ = aggregate(verdicts)
    assert verdict == "Mixed"


def test_insufficient_when_2_relevant_and_cannot():
    # 2 relevant papers (not enough), rest Cannot determine
    verdicts = ["Supported", "Contradicted"] + ["Cannot determine"] * 5
    verdict, _ = aggregate(verdicts)
    assert verdict == "Insufficient evidence"


def test_mostly_supported_clear_case():
    verdicts = ["Supported"] * 8 + ["Contradicted"] * 2
    verdict, _ = aggregate(verdicts)
    assert verdict == "Mostly supported"


def test_mostly_contradicted_clear_case():
    verdicts = ["Contradicted"] * 8 + ["Supported"] * 2
    verdict, _ = aggregate(verdicts)
    assert verdict == "Mostly contradicted"


def test_mixed_with_all_three_buckets():
    # 3 supporting, 2 partial, 2 contradicting → 3/7=0.43, 2/7=0.29 → Mixed
    verdicts = (
        ["Supported"] * 3
        + ["Partially supported"] * 2
        + ["Contradicted"] * 2
    )
    verdict, _ = aggregate(verdicts)
    assert verdict == "Mixed"


def test_explanation_string_is_returned():
    _, explanation = aggregate(["Supported"] * 8 + ["Contradicted"] * 2)
    assert isinstance(explanation, str)
    assert len(explanation) > 0


# ---------------------------------------------------------------------------
# infer_study_type() — basic coverage
# ---------------------------------------------------------------------------

def test_infer_systematic_review():
    result = infer_study_type("A systematic review of welfare interventions in LMICs.")
    assert result == "Systematic review / meta-analysis"


def test_infer_meta_analysis():
    result = infer_study_type("A meta-analysis of 42 studies on cattle lameness.")
    assert result == "Systematic review / meta-analysis"


def test_infer_rct():
    result = infer_study_type("A randomized controlled trial of tethering modifications.")
    assert result == "RCT"


def test_infer_cohort():
    result = infer_study_type("A longitudinal study of 500 smallholder farmers over 3 years.")
    assert result == "Cohort study"


def test_infer_cross_sectional():
    result = infer_study_type("A cross-sectional survey of 200 dairy farmers in Maharashtra.")
    assert "survey" in result.lower() or "cross" in result.lower()


def test_review_word_alone_does_not_trigger_review_type():
    # "reviewed" or "we review" should not fire the Review label
    result = infer_study_type(
        "We reviewed the welfare of 50 cows in a longitudinal study over 12 months."
    )
    # 'longitudinal study' should fire first → Cohort study, not Review
    assert result == "Cohort study"


def test_unknown_returns_observational():
    result = infer_study_type("Farmers in Bihar reported improved herd health.")
    assert result == "Observational / other"
