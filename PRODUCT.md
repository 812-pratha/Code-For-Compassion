# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Hackathon judges and the CALF Research team evaluating the prototype. Secondary audience: researchers, campaigners, and writers in the animal welfare field who repeat findings from academic papers and reports.

## Product Purpose

SourceCheck lets a user paste a research claim and the URL or DOI of its cited source, then returns a structured verdict — Supported / Partially supported / Overstated / Contradicted / Cannot determine — with a verbatim quote from the source and a brief explanation. The core promise: a claim checked against the source it cites, in minutes rather than hours. A second mode searches open-access literature and returns an aggregate verdict across up to eight papers when no citation is at hand.

## Positioning

The only tool that verifies whether a specific animal welfare claim is backed by the specific source it cites — not just plausible, but traceable. Quote verification is enforced in code: if the returned quote cannot be found in the extracted source text, the verdict is overridden to Cannot determine.

## Operating Context

Used in a browser. The user pastes a claim (copied from a report, campaign brief, or social post) and a source URL or DOI. The tool fetches the source, extracts text, calls an LLM judge, and returns the result on the same page. No login, no history.

## Capabilities and Constraints

- Mode A: claim + source URL or DOI → single-paper verdict with verified verbatim quote
- Mode B: claim only → up to 8 open-access papers retrieved (OpenAlex + Europe PMC), each judged, aggregate verdict returned
- Verdicts: Supported / Partially supported / Overstated / Contradicted / Cannot determine
- Aggregate verdicts: Mostly supported / Mixed / Mostly contradicted / Insufficient evidence (requires ≥ 3 relevant papers)
- If the source cannot be fetched or text cannot be extracted: returns Cannot determine with the reason
- Open-access copies tried before paywalled publisher pages (Semantic Scholar, Unpaywall)
- OCR available as fallback for scanned PDFs if Tesseract is installed
- Backend: Python 3.11, FastAPI. Frontend: single static HTML page, no framework

## Brand Commitments

Built for CALF Research (Centre for Animal Life and Farming). Header uses CALF's dark brown (#2B1D0E). Name: SourceCheck. Tone: direct, plain, research-grade — not chatty.

## Evidence on Hand

- static/index.html — the single-page frontend
- main.py — FastAPI routes: GET / and POST /check (Mode A), POST /check-uncited (Mode B)
- fetcher.py, judge.py, verifier.py, searcher.py, aggregator.py, mode_b.py — backend pipeline
- Hackathon problem statement from CALF Research confirmed the tool is on-spec

## Product Principles

1. **Honest by default.** When in doubt, return Cannot determine rather than guess.
2. **Every verdict must be traceable.** A quote with no source backing it is not a verdict.
3. **Speed over completeness.** A rough answer in 60 seconds beats a thorough answer in an hour.
