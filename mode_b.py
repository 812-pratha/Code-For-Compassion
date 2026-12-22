"""
Mode B: fact-check a claim without a citation.

Pipeline
--------
  1. search_all(claim)              → up to 8 papers with abstracts
  2. is_relevant_abstract filter    → drop off-topic papers; saves token cost
  3. For each relevant paper (concurrent, semaphore=4):
       a. judge_claim(abstract, is_abstract=True)      ← fast path
       b. If verdict == Cannot determine AND open_access_url exists:
          fetch_source(url) → re-judge (is_abstract=False)   ← upgrade path
  4. aggregate(verdicts)            → Mostly supported / Mixed / etc.

The semaphore (limit=4) caps concurrent OpenRouter calls so we don't hit
rate limits when judging several papers at once.
"""
import asyncio
import sys
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel

from aggregator import aggregate, infer_study_type, is_relevant_abstract
from fetcher import fetch_source
from judge import judge_claim, JudgeResult, Verdict
from searcher import search_all, Paper

load_dotenv()

SEMAPHORE_LIMIT = 4


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class PerPaperResult(BaseModel):
    doi: Optional[str] = None
    title: str
    year: Optional[int] = None
    study_type: str                # inferred from abstract keywords
    verdict: str
    quote: str
    reasoning: str
    quote_verified: bool
    judged_on: str                 # "abstract" | "full_text"
    source_api: str                # "openalex" | "europepmc"


class ModeBResponse(BaseModel):
    aggregate_verdict: str
    aggregate_explanation: str
    papers_found: int              # returned by search before relevance filter
    papers_relevant: int           # passed the keyword relevance filter
    papers_judged: int             # actually sent to the judge
    queries_used: list[str]
    per_paper: list[PerPaperResult]


# ---------------------------------------------------------------------------
# Per-paper judging
# ---------------------------------------------------------------------------

async def _judge_paper(
    claim: str,
    paper: Paper,
    sem: asyncio.Semaphore,
) -> PerPaperResult:
    """
    Judge one paper under the shared semaphore.

    Fast path:   judge the abstract with is_abstract=True.
    Upgrade path: if the abstract yields Cannot determine and an OA URL exists,
                  fetch full text and re-judge.  Keep the upgrade only if the
                  full-text verdict is not also Cannot determine.
    """
    async with sem:
        result: JudgeResult = await judge_claim(
            claim, paper.abstract, is_abstract=True
        )
        judged_on = "abstract"

        if result.verdict == Verdict.CANNOT_DETERMINE and paper.open_access_url:
            full_text, err = await fetch_source(paper.open_access_url)
            if full_text and not err:
                upgraded = await judge_claim(claim, full_text, is_abstract=False)
                if upgraded.verdict != Verdict.CANNOT_DETERMINE:
                    result = upgraded
                    judged_on = "full_text"

    return PerPaperResult(
        doi=paper.doi,
        title=paper.title,
        year=paper.year,
        study_type=infer_study_type(paper.abstract),
        verdict=result.verdict.value,
        quote=result.quote,
        reasoning=result.reasoning,
        quote_verified=result.quote_verified,
        judged_on=judged_on,
        source_api=paper.source_api,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def run(claim: str) -> ModeBResponse:
    """Full Mode B pipeline. Called by /check-uncited."""
    papers, queries = await search_all(claim)
    papers_found = len(papers)

    relevant = [p for p in papers if is_relevant_abstract(claim, p.abstract)]
    papers_relevant = len(relevant)

    if not relevant:
        return ModeBResponse(
            aggregate_verdict="Insufficient evidence",
            aggregate_explanation=(
                "No papers passed the relevance filter. "
                "The search returned results but none appeared to address the claim."
            ),
            papers_found=papers_found,
            papers_relevant=0,
            papers_judged=0,
            queries_used=queries,
            per_paper=[],
        )

    sem = asyncio.Semaphore(SEMAPHORE_LIMIT)
    tasks = [_judge_paper(claim, p, sem) for p in relevant]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    per_paper: list[PerPaperResult] = [r for r in results if isinstance(r, PerPaperResult)]

    verdicts = [r.verdict for r in per_paper]
    agg_verdict, agg_explanation = aggregate(verdicts)

    return ModeBResponse(
        aggregate_verdict=agg_verdict,
        aggregate_explanation=agg_explanation,
        papers_found=papers_found,
        papers_relevant=papers_relevant,
        papers_judged=len(per_paper),
        queries_used=queries,
        per_paper=per_paper,
    )


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    async def main() -> None:
        if len(sys.argv) < 2:
            print('Usage: python mode_b.py "<claim>"')
            return

        claim = " ".join(sys.argv[1:])
        print(f"Claim: {claim}\n{'-' * 60}")

        response = await run(claim)

        print("Queries used:")
        for q in response.queries_used:
            print(f"  - {q}")

        print(f"\nPapers: {response.papers_found} found -> "
              f"{response.papers_relevant} relevant -> "
              f"{response.papers_judged} judged")

        print(f"\n{'=' * 60}")
        print(f"  AGGREGATE: {response.aggregate_verdict}")
        print(f"  {response.aggregate_explanation}")
        print(f"{'=' * 60}\n")

        for i, p in enumerate(response.per_paper, 1):
            ft = " [full text]" if p.judged_on == "full_text" else ""
            qv = "verified" if p.quote_verified else "UNVERIFIED"
            print(f"  {i}. [{p.verdict}]{ft}")
            print(f"     {p.title[:75]}")
            print(f"     {p.year or '?'} | {p.study_type} | quote {qv}")
            if p.quote:
                print(f"     \"{p.quote[:120]}\"")
            print(f"     {p.reasoning[:200]}")
            print()

    asyncio.run(main())
