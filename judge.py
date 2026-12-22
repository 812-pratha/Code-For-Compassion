"""
LLM-based claim verifier using an OpenAI-compatible client pointed at OpenRouter.

Flow:
  1. Truncate source text to fit context (generous limit for Gemini Flash 1M window)
  2. Call judge model with structured-output prompt
  3. Parse JSON response → JudgeResult
  4. Verify the returned quote exists in the source (via verifier.py)
  5. If quote verification fails, override verdict to Cannot determine

Recommended model (set in .env):
  JUDGE_MODEL=google/gemini-3.8-flash
"""
import json
import os
import re
from enum import Enum
from typing import Optional

from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel

from verifier import verify_quote

load_dotenv()

MAX_SOURCE_CHARS = 50_000  # ~12k tokens; well within Gemini Flash's 1M window

SYSTEM_PROMPT = """\
You are a scientific fact-checker specialising in animal welfare and farming research. \
You evaluate claims about welfare interventions, farming practices, One Health approaches, \
and cost-effectiveness, with particular attention to low- and middle-income country (LMIC) \
contexts.

Given a CLAIM and the text of its cited SOURCE, determine whether the source supports the claim.

Respond with valid JSON ONLY — no markdown fences, no commentary outside the JSON:
{
  "verdict": "<Supported | Partially supported | Overstated | Contradicted | Cannot determine>",
  "quote": "<verbatim passage from the source most relevant to the claim>",
  "reasoning": "<2–3 sentence explanation of the verdict>"
}

Verdict definitions:
- Supported: source directly and fully supports the claim as stated
- Partially supported: source gives partial support but with notable caveats or scope limits
- Overstated: claim goes further than what the source actually asserts
- Contradicted: source says the opposite of, or is incompatible with, the claim
- Cannot determine: source lacks sufficient information to evaluate the claim

Rules:
- The quote MUST be copied verbatim from the provided source text. Do not paraphrase.
- Judge only on the provided source text — no external knowledge.
- Be alert to LMIC/India-specific context: global or Western findings may not generalise.
- If in doubt, prefer Cannot determine over a speculative verdict."""


class Verdict(str, Enum):
    SUPPORTED = "Supported"
    PARTIALLY_SUPPORTED = "Partially supported"
    OVERSTATED = "Overstated"
    CONTRADICTED = "Contradicted"
    CANNOT_DETERMINE = "Cannot determine"


class JudgeResult(BaseModel):
    verdict: Verdict
    quote: str
    reasoning: str
    quote_verified: bool
    source_chars: int


def _client() -> AsyncOpenAI:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise EnvironmentError("GOOGLE_API_KEY not set in .env")
    # Google AI Studio has an OpenAI-compatible endpoint; fall back to OpenRouter
    if os.getenv("GOOGLE_API_KEY"):
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    else:
        base_url = "https://openrouter.ai/api/v1"
    return AsyncOpenAI(api_key=api_key, base_url=base_url)


def _model() -> str:
    return os.getenv("JUDGE_MODEL", "gemini-3.8-flash")


def _truncate(text: str, max_chars: int = MAX_SOURCE_CHARS) -> str:
    """Keep first 70% + last 30% to cover abstract and conclusions."""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.7)
    tail = max_chars - head
    return text[:head] + "\n\n[...truncated...]\n\n" + text[-tail:]


def _parse_response(content: str) -> dict:
    """Strip markdown fences if present, then parse JSON."""
    content = re.sub(r"```(?:json)?\s*", "", content).strip()
    return json.loads(content)


async def judge_claim(
    claim: str, source_text: str, is_abstract: bool = False
) -> JudgeResult:
    """
    Send claim + source to the LLM and return a verified JudgeResult.
    If the returned quote is not found in source_text, verdict becomes Cannot determine.

    is_abstract: set True when source_text is only an abstract (Mode B fast path).
    Adds a note to the prompt warning the model that absence ≠ contradiction.
    """
    truncated = _truncate(source_text)

    abstract_note = (
        "NOTE: You are reading only an abstract. "
        "Absence of a statement is NOT contradiction. "
        "Use Contradicted only if the text directly states the opposite of the claim.\n\n"
    ) if is_abstract else ""

    user_msg = f"{abstract_note}CLAIM:\n{claim}\n\nSOURCE TEXT:\n{truncated}"

    try:
        response = await _client().chat.completions.create(
            model=_model(),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0,
        )
        raw = response.choices[0].message.content or ""
    except Exception as exc:
        return JudgeResult(
            verdict=Verdict.CANNOT_DETERMINE,
            quote="",
            reasoning=f"Judge API call failed: {exc}",
            quote_verified=False,
            source_chars=len(source_text),
        )

    try:
        data = _parse_response(raw)
    except (json.JSONDecodeError, ValueError):
        return JudgeResult(
            verdict=Verdict.CANNOT_DETERMINE,
            quote="",
            reasoning=f"Model returned unparseable response: {raw[:200]}",
            quote_verified=False,
            source_chars=len(source_text),
        )

    verdict_str = data.get("verdict", "Cannot determine")
    try:
        verdict = Verdict(verdict_str)
    except ValueError:
        verdict = Verdict.CANNOT_DETERMINE

    quote = data.get("quote", "")
    reasoning = data.get("reasoning", "")
    verified = verify_quote(source_text, quote)

    if not verified:
        verdict = Verdict.CANNOT_DETERMINE
        reasoning = (
            "The quote returned by the model could not be located in the extracted "
            f"source text, so the verdict cannot be confirmed. "
            f"Original reasoning: {reasoning}"
        )

    return JudgeResult(
        verdict=verdict,
        quote=quote,
        reasoning=reasoning,
        quote_verified=verified,
        source_chars=len(source_text),
    )


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio

    _SOURCE = """\
A study of 240 smallholder dairy farmers in Maharashtra found that simple modifications \
to tethering systems reduced lameness prevalence by 34% over six months (95% CI: 28–40%). \
The intervention cost approximately INR 450 per animal and was adopted voluntarily by 78% \
of participating farmers without external subsidy."""

    _CLAIM = (
        "Tethering modifications reduced lameness by over 30% among smallholder "
        "dairy farmers in Maharashtra."
    )

    async def main() -> None:
        result = await judge_claim(_CLAIM, _SOURCE)
        print(result.model_dump_json(indent=2))

    asyncio.run(main())
