# SourceCheck

Fact-checks animal/farming research claims against their cited source.
Stack: Python 3.11, FastAPI, single static HTML frontend, Anthropic API.
Rules:

- Verdicts: Supported / Partially supported / Overstated / Contradicted / Cannot determine
- Every verdict must include a verbatim quote; verify the quote exists in the source text in code.
- If the source can't be fetched or read fully, return Cannot determine with the reason. Never guess.
- Keep it simple: no databases, no auth. Small functions, with tests for the verifier.
- Secrets only via .env. Commit after each working step.
