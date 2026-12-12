"""
SourceCheck — FastAPI backend.

Routes:
  GET  /               → static/index.html
  POST /check          → Mode A: { claim, source_url } → CheckResponse
  POST /check-uncited  → Mode B: { claim }             → ModeBResponse
"""
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from fetcher import fetch_source
from judge import judge_claim, JudgeResult, Verdict
from mode_b import run as run_mode_b, ModeBResponse

load_dotenv()

app = FastAPI(title="SourceCheck", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).parent / "static"


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class CheckRequest(BaseModel):
    claim: str
    source_url: str


class CheckResponse(BaseModel):
    verdict: str
    quote: str
    reasoning: str
    quote_verified: bool
    source_chars: int
    source_url: str
    fetch_error: str | None = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
async def serve_index() -> FileResponse:
    index = STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(index)


@app.post("/check", response_model=CheckResponse)
async def check_claim(req: CheckRequest) -> CheckResponse:
    if not req.claim.strip():
        raise HTTPException(status_code=422, detail="claim cannot be empty")
    if not req.source_url.strip():
        raise HTTPException(status_code=422, detail="source_url cannot be empty")

    source_text, fetch_error = await fetch_source(req.source_url)

    # If we got nothing at all, return Cannot determine immediately
    if not source_text:
        return CheckResponse(
            verdict=Verdict.CANNOT_DETERMINE.value,
            quote="",
            reasoning=f"Source could not be fetched: {fetch_error}",
            quote_verified=False,
            source_chars=0,
            source_url=req.source_url,
            fetch_error=fetch_error,
        )

    result: JudgeResult = await judge_claim(req.claim, source_text)

    return CheckResponse(
        verdict=result.verdict.value,
        quote=result.quote,
        reasoning=result.reasoning,
        quote_verified=result.quote_verified,
        source_chars=result.source_chars,
        source_url=req.source_url,
        fetch_error=fetch_error,
    )


class UncitedRequest(BaseModel):
    claim: str


@app.post("/check-uncited", response_model=ModeBResponse)
async def check_uncited(req: UncitedRequest) -> ModeBResponse:
    if not req.claim.strip():
        raise HTTPException(status_code=422, detail="claim cannot be empty")
    return await run_mode_b(req.claim)


# Mount static files last so the explicit routes above take precedence
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
