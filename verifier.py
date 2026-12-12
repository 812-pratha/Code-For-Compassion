"""
Quote verification: checks whether a quote exists (normalized) within source text.
Normalization handles common PDF extraction artefacts without needing fuzzy matching.
"""
import re
import unicodedata


def normalize_text(text: str) -> str:
    """
    Prepare text for substring comparison:
    - NFKC unicode (resolves ligatures: ﬁ→fi, ﬀ→ff, etc.)
    - Remove PDF soft-hyphen line-breaks  ("signi-\\nficant" → "significant")
    - Collapse all whitespace to a single space
    - Lowercase
    """
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"-\s*\n\s*", "", text)       # hyphenated line-breaks
    text = re.sub(r"\s+", " ", text)             # collapse whitespace
    return text.strip().lower()


def verify_quote(source_text: str, quote: str) -> bool:
    """Return True if quote (normalized) is a substring of source_text (normalized)."""
    if not quote or not source_text:
        return False
    return normalize_text(quote) in normalize_text(source_text)
