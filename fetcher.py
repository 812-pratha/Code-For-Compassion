"""
Fetches and extracts source text from a URL or DOI.

Resolution order for DOIs:
  1. Semantic Scholar open-access PDF/URL
  2. Unpaywall open-access PDF/URL  (set UNPAYWALL_EMAIL in .env for best results)
  3. Direct doi.org resolution

Extraction pipeline:
  HTML  → trafilatura
  PDF   → pdfplumber  → OCR fallback (requires Tesseract + poppler installed)
"""
import io
import os
import re
from typing import Optional

import httpx
import trafilatura
import pdfplumber

# OCR is optional — gracefully skipped if Tesseract / poppler not installed
try:
    from pdf2image import convert_from_bytes
    import pytesseract
    _OCR_AVAILABLE = True
except (ImportError, Exception):
    _OCR_AVAILABLE = False

DOI_RE = re.compile(r"^10\.\d{4,}/\S+")

PAYWALL_SIGNALS = [
    "sign in to access",
    "log in to view",
    "access denied",
    "subscription required",
    "institutional access",
    "purchase this article",
    "buy this article",
    "you do not have access",
    "please login",
    "create a free account to continue",
    "register to read",
]

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; SourceCheck/1.0; "
        "hackathon prototype; contact via GitHub)"
    )
}

MIN_CONTENT_CHARS = 300  # fewer than this after extraction → treat as failed


# ---------------------------------------------------------------------------
# DOI helpers
# ---------------------------------------------------------------------------

def is_doi(text: str) -> bool:
    cleaned = re.sub(r"^(https?://doi\.org/|doi:\s*)", "", text.strip(), flags=re.IGNORECASE)
    return bool(DOI_RE.match(cleaned))


def clean_doi(text: str) -> str:
    return re.sub(r"^(https?://doi\.org/|doi:\s*)", "", text.strip(), flags=re.IGNORECASE)


# ---------------------------------------------------------------------------
# Paywall detection
# ---------------------------------------------------------------------------

def _is_paywall(text: str) -> bool:
    if len(text.strip()) < MIN_CONTENT_CHARS:
        return True
    snippet = text[:3000].lower()
    return any(sig in snippet for sig in PAYWALL_SIGNALS)


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def _extract_pdf(data: bytes) -> str:
    """Extract text from PDF bytes. OCR fallback for scanned documents."""
    text = ""
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages = [p.extract_text() or "" for p in pdf.pages[:40]]
            text = "\n".join(pages)
    except Exception:
        pass

    if len(text.strip()) < 200 and _OCR_AVAILABLE:
        try:
            images = convert_from_bytes(data, first_page=1, last_page=20, dpi=200)
            ocr_pages = [pytesseract.image_to_string(img) for img in images]
            ocr_text = "\n".join(ocr_pages)
            if len(ocr_text.strip()) > len(text.strip()):
                text = ocr_text
        except Exception:
            pass

    return text


# ---------------------------------------------------------------------------
# Core HTTP fetch
# ---------------------------------------------------------------------------

async def _fetch_url(url: str, timeout: int = 25) -> tuple[str, Optional[str]]:
    """Fetch a single URL and return (extracted_text, error). Never raises."""
    try:
        async with httpx.AsyncClient(
            headers=REQUEST_HEADERS,
            follow_redirects=True,
            timeout=timeout,
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()

        content_type = resp.headers.get("content-type", "")
        is_pdf = "application/pdf" in content_type or url.lower().split("?")[0].endswith(".pdf")

        if is_pdf:
            text = _extract_pdf(resp.content)
            if not text.strip():
                suffix = "" if _OCR_AVAILABLE else " (install Tesseract + poppler to enable OCR)"
                return "", f"PDF could not be parsed{suffix}"
            return text, None

        # HTML / plain text
        text = trafilatura.extract(resp.text) or ""
        if not text.strip():
            # trafilatura gave up — rough strip of HTML tags as fallback
            text = re.sub(r"<[^>]+>", " ", resp.text)
            text = re.sub(r"\s+", " ", text).strip()

        return text, None

    except httpx.HTTPStatusError as exc:
        return "", f"HTTP {exc.response.status_code} from {url}"
    except httpx.RequestError as exc:
        return "", f"Network error: {exc}"
    except Exception as exc:
        return "", f"Unexpected error fetching {url}: {exc}"


# ---------------------------------------------------------------------------
# Open-access discovery
# ---------------------------------------------------------------------------

async def _find_open_access_url(doi: str) -> Optional[str]:
    """
    Query Semantic Scholar then Unpaywall for a freely accessible copy.
    Returns a URL if found, else None.
    """
    async with httpx.AsyncClient(
        headers=REQUEST_HEADERS, timeout=10, follow_redirects=True
    ) as client:

        # 1. Semantic Scholar
        try:
            resp = await client.get(
                f"https://api.semanticscholar.org/graph/v1/paper/{doi}",
                params={"fields": "openAccessPdf"},
            )
            if resp.status_code == 200:
                info = resp.json().get("openAccessPdf") or {}
                if info.get("url"):
                    return info["url"]
        except Exception:
            pass

        # 2. Unpaywall  (free; uses your email as a contact identifier)
        email = os.getenv("UNPAYWALL_EMAIL", "sourcecheck-prototype@example.com")
        try:
            resp = await client.get(
                f"https://api.unpaywall.org/v2/{doi}",
                params={"email": email},
            )
            if resp.status_code == 200:
                loc = resp.json().get("best_oa_location") or {}
                url = loc.get("url_for_pdf") or loc.get("url")
                if url:
                    return url
        except Exception:
            pass

    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def fetch_source(url_or_doi: str) -> tuple[str, Optional[str]]:
    """
    Returns (source_text, error_message).
    source_text is an empty string when error_message is set.
    """
    url_or_doi = url_or_doi.strip()

    if is_doi(url_or_doi):
        doi = clean_doi(url_or_doi)

        # Try open-access copy first
        oa_url = await _find_open_access_url(doi)
        if oa_url:
            text, err = await _fetch_url(oa_url)
            if text and not _is_paywall(text):
                return text, None

        # Fall back to doi.org resolution
        text, err = await _fetch_url(f"https://doi.org/{doi}")
        if err:
            return "", f"Could not fetch DOI {doi}: {err}"
        if _is_paywall(text):
            return "", (
                "Source is behind a paywall and no open-access copy was found. "
                "Try a direct URL to a freely available version (arXiv, PubMed, author page)."
            )
        return text, None

    else:
        text, err = await _fetch_url(url_or_doi)
        if err:
            return "", err
        if _is_paywall(text):
            return "", "Source appears to require authentication or is behind a paywall."
        return text, None


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio
    import sys

    async def main() -> None:
        if len(sys.argv) < 2:
            print("Usage: python fetcher.py <url-or-doi>")
            return
        text, err = await fetch_source(sys.argv[1])
        if err:
            print(f"ERROR: {err}")
        else:
            print(f"[OK] {len(text):,} chars extracted")
            print(text[:600])

    asyncio.run(main())
