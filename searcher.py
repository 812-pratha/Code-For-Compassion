"""
Paper search for Mode B — no API keys required.

Sources
-------
  OpenAlex   (api.openalex.org)  — broad coverage, OA flag, abstract via inverted index
  Europe PMC (ebi.ac.uk)         — strong life-sciences / veterinary coverage, plain abstract

Pipeline
--------
  1. LLM generates 3 search queries (specific → broader → broadest)
  2. Both sources queried for all 3 queries concurrently via asyncio.gather
  3. Deduplicate by normalised DOI, then by normalised title
  4. Return up to MAX_PAPERS papers that have an abstract
"""
import asyncio
import json
import os
import re
import unicodedata
from typing import Optional

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel

load_dotenv()

MAX_PAPERS = 8
RESULTS_PER_SOURCE_PER_QUERY = 5
_EMAIL = os.getenv("UNPAYWALL_EMAIL", "sourcecheck-prototype@example.com")

REQUEST_HEADERS = {
    "User-Agent": f"SourceCheck/1.0 (mailto:{_EMAIL})",
}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class Paper(BaseModel):
    doi: Optional[str] = None
    title: str
    abstract: str
    year: Optional[int] = None
    open_access_url: Optional[str] = None
    source_api: str  # "openalex" | "europepmc"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _reconstruct_abstract(inverted_index: Optional[dict]) -> str:
    """Reconstruct OpenAlex abstract from inverted-index format {word: [positions]}."""
    if not inverted_index:
        return ""
    positions: dict[int, str] = {}
    for word, pos_list in inverted_index.items():
        for pos in pos_list:
            positions[pos] = word
    return " ".join(positions[i] for i in sorted(positions))


def _normalise_doi(doi: Optional[str]) -> Optional[str]:
    if not doi:
        return None
    doi = doi.strip().lower()
    return re.sub(r"^https?://doi\.org/", "", doi)


def _normalise_title(title: str) -> str:
    t = unicodedata.normalize("NFKD", title).lower()
    t = re.sub(r"[^\w\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------------------
# Query generation (one LLM call)
# ---------------------------------------------------------------------------

async def generate_queries(claim: str) -> list[str]:
    """
    Ask the LLM for 3 search queries: specific → broader → broadest.
    Returns a list of strings (at most 3).
    """
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise EnvironmentError("GOOGLE_API_KEY not set in .env")
    base_url = (
        "https://generativelanguage.googleapis.com/v1beta/openai/"
        if os.getenv("GOOGLE_API_KEY")
        else "https://openrouter.ai/api/v1"
    )
    model = os.getenv("JUDGE_MODEL", "gemini-3.8-flash")
    client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    system = (
        "You are a research librarian specialising in animal welfare, farming, and "
        "One Health research in low- and middle-income countries. "
        "Given a claim, generate exactly 3 search queries for academic databases "
        "(OpenAlex, PubMed). Go from specific to broader. "
        "Use AND/OR operators. Return a JSON array of 3 strings — no other text."
    )
    user = f"Claim: {claim}"

    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0,
        )
        raw = re.sub(r"```(?:json)?\s*", "", response.choices[0].message.content or "").strip()
    except Exception:
        return [claim]  # API error — fall back to raw claim as query

    try:
        queries = json.loads(raw)
        if isinstance(queries, list):
            return [str(q) for q in queries[:3]]
    except (json.JSONDecodeError, ValueError):
        pass
    return [claim]  # fallback: use the raw claim as one query


# ---------------------------------------------------------------------------
# Source-specific search functions
# ---------------------------------------------------------------------------

async def _search_openalex(query: str, client: httpx.AsyncClient) -> list[Paper]:
    try:
        resp = await client.get(
            "https://api.openalex.org/works",
            params={
                "search": query,
                "per-page": RESULTS_PER_SOURCE_PER_QUERY,
                "select": "doi,title,publication_year,open_access,abstract_inverted_index",
                "mailto": _EMAIL,
            },
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
    except Exception:
        return []

    papers = []
    for w in results:
        abstract = _reconstruct_abstract(w.get("abstract_inverted_index"))
        if not abstract:
            continue

        oa_info = w.get("open_access") or {}
        oa_url = oa_info.get("oa_url") if oa_info.get("is_oa") else None

        papers.append(Paper(
            doi=_normalise_doi(w.get("doi")),
            title=w.get("title") or "",
            abstract=abstract,
            year=w.get("publication_year"),
            open_access_url=oa_url,
            source_api="openalex",
        ))
    return papers


async def _search_europepmc(query: str, client: httpx.AsyncClient) -> list[Paper]:
    try:
        resp = await client.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={
                "query": query,
                "format": "json",
                "pageSize": RESULTS_PER_SOURCE_PER_QUERY,
                "resultType": "core",
            },
        )
        resp.raise_for_status()
        results = resp.json().get("resultList", {}).get("result", [])
    except Exception:
        return []

    papers = []
    for w in results:
        abstract = (w.get("abstractText") or "").strip()
        if not abstract:
            continue

        # Best open-access URL: prefer PDF over HTML
        oa_url = None
        if w.get("isOpenAccess") == "Y":
            url_entries = w.get("fullTextUrlList", {}).get("fullTextUrl", [])
            pdf = next(
                (u["url"] for u in url_entries if "pdf" in u.get("documentStyle", "").lower()),
                None,
            )
            html = next((u["url"] for u in url_entries), None)
            oa_url = pdf or html

        year = None
        try:
            year = int(w["pubYear"])
        except (KeyError, ValueError, TypeError):
            pass

        papers.append(Paper(
            doi=_normalise_doi(w.get("doi")),
            title=w.get("title") or "",
            abstract=abstract,
            year=year,
            open_access_url=oa_url,
            source_api="europepmc",
        ))
    return papers


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def _deduplicate(papers: list[Paper]) -> list[Paper]:
    """Remove duplicates by DOI first, then by normalised title."""
    seen_dois: set[str] = set()
    seen_titles: set[str] = set()
    out: list[Paper] = []

    for p in papers:
        if p.doi:
            if p.doi in seen_dois:
                continue
            seen_dois.add(p.doi)

        norm = _normalise_title(p.title)
        if norm in seen_titles:
            continue
        seen_titles.add(norm)

        out.append(p)
    return out


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def search_all(claim: str) -> tuple[list[Paper], list[str]]:
    """
    Generate queries, search both APIs concurrently, deduplicate.
    Returns (papers, queries_used).
    """
    queries = await generate_queries(claim)

    async with httpx.AsyncClient(
        headers=REQUEST_HEADERS, timeout=25, follow_redirects=True
    ) as client:
        tasks = []
        for q in queries:
            tasks.append(_search_openalex(q, client))
            tasks.append(_search_europepmc(q, client))

        batches = await asyncio.gather(*tasks, return_exceptions=True)

    all_papers: list[Paper] = []
    for batch in batches:
        if isinstance(batch, list):
            all_papers.extend(batch)

    deduped = _deduplicate(all_papers)
    return deduped[:MAX_PAPERS], queries


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    async def main() -> None:
        if len(sys.argv) < 2:
            print('Usage: python searcher.py "<claim>"')
            return
        claim = " ".join(sys.argv[1:])
        print(f"Claim: {claim}\n")

        papers, queries = await search_all(claim)
        print(f"Queries generated:")
        for q in queries:
            print(f"  • {q}")
        print(f"\nFound {len(papers)} papers after deduplication:\n")
        for i, p in enumerate(papers, 1):
            oa_flag = "OA" if p.open_access_url else "  "
            print(f"  {i}. [{oa_flag}] {p.year or '????'} | {p.source_api:<10} | {p.title[:70]}")
            if p.doi:
                print(f"       DOI: {p.doi}")
            print(f"       {p.abstract[:160].strip()}...")
            print()

    asyncio.run(main())
