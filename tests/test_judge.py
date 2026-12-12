"""
Integration tests for judge.py.
These call the real OpenRouter API — skip them in CI with:
  pytest -m "not integration"
"""
import pytest
from judge import judge_claim, Verdict

# A concise fixture source so the test is fast and cheap
_SOURCE = """\
A study of 240 smallholder dairy farmers in Maharashtra found that simple modifications \
to tethering systems reduced lameness prevalence by 34% over six months (95% CI: 28–40%). \
The intervention cost approximately INR 450 per animal and was adopted voluntarily by 78% \
of participating farmers without external subsidy. No adverse welfare outcomes were recorded \
in the control group, which received standard husbandry advice only."""


@pytest.mark.integration
async def test_supported_claim():
    result = await judge_claim(
        "Tethering modifications reduced lameness by over 30% among smallholder dairy farmers in Maharashtra.",
        _SOURCE,
    )
    assert result.verdict == Verdict.SUPPORTED
    assert result.quote_verified is True
    assert result.quote != ""


@pytest.mark.integration
async def test_contradicted_claim():
    result = await judge_claim(
        "Farmers received a government subsidy to adopt the tethering modifications.",
        _SOURCE,
    )
    assert result.verdict in (
        Verdict.CONTRADICTED,
        Verdict.OVERSTATED,
        Verdict.PARTIALLY_SUPPORTED,
    )


@pytest.mark.integration
async def test_cannot_determine_on_unrelated_claim():
    result = await judge_claim(
        "Poultry mortality rates in Bangladesh decreased by 20% after vaccination campaigns.",
        _SOURCE,
    )
    assert result.verdict == Verdict.CANNOT_DETERMINE
