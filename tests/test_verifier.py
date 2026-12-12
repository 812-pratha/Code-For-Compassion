"""Unit tests for verifier.py — no network, no LLM."""
import pytest
from verifier import normalize_text, verify_quote


# --- normalize_text ---

def test_normalize_collapses_whitespace():
    assert normalize_text("hello   world\nfoo") == "hello world foo"


def test_normalize_lowercases():
    assert normalize_text("Hello World") == "hello world"


def test_normalize_ligatures():
    # ﬁ (U+FB01) and ﬀ (U+FB00) should become fi and ff via NFKC
    assert normalize_text("signiﬁcant ﬁndings") == "significant findings"
    assert normalize_text("eﬀective") == "effective"


def test_normalize_soft_hyphen_linebreak():
    # PDF line-break hyphens: "signi-\nficant" → "significant"
    assert normalize_text("signi-\nficant") == "significant"


# --- verify_quote ---

def test_exact_match():
    source = "Animal welfare interventions in India show promising results."
    assert verify_quote(source, "Animal welfare interventions in India")


def test_whitespace_variation():
    source = "lameness  prevalence  was   reduced  by  34%"
    assert verify_quote(source, "lameness prevalence was reduced by 34%")


def test_case_insensitive():
    assert verify_quote("The Quick Brown Fox", "quick brown fox")


def test_ligature_in_quote():
    source = "significant findings emerged from this study"
    # Quote uses ﬁ ligature as an LLM might copy from a PDF-extracted source
    assert verify_quote(source, "signiﬁcant ﬁndings")


def test_hyphenated_linebreak_in_source():
    source = "The signi-\nficant finding of this study was a 34% reduction."
    assert verify_quote(source, "significant finding of this study")


def test_missing_quote_returns_false():
    assert not verify_quote("The quick brown fox", "lazy dog")


def test_empty_quote_returns_false():
    assert not verify_quote("Some source text here.", "")


def test_empty_source_returns_false():
    assert not verify_quote("", "some quote")


def test_both_empty_returns_false():
    assert not verify_quote("", "")


def test_quote_longer_than_source_returns_false():
    assert not verify_quote("short", "this is much longer than the source text")
