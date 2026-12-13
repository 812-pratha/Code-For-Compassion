"""
Evaluation runner for SourceCheck Mode A.

Usage:
    python evaluation/run_eval.py

Reads evaluation/claims.json, calls POST /check for each case (against a
running local server), saves results to evaluation/results.json, and prints
accuracy + a confusion table.

Requires the server to be running:
    uvicorn main:app --port 8000

Environment:
    EVAL_BASE_URL — base URL of the running server (default: http://localhost:8000)
    EVAL_TIMEOUT  — per-request timeout in seconds (default: 60)
"""
import asyncio
import json
import os
import time
from pathlib import Path

import httpx

HERE = Path(__file__).parent
CLAIMS_FILE = HERE / "claims.json"
RESULTS_FILE = HERE / "results.json"

BASE_URL = os.getenv("EVAL_BASE_URL", "http://localhost:8000")
TIMEOUT = int(os.getenv("EVAL_TIMEOUT", "60"))

# Map expected_verdict strings from claims.json to canonical Verdict strings
# so comparisons survive minor label differences.
LABEL_MAP = {
    "supported":           "Supported",
    "partially supported": "Partially supported",
    "partly supported":    "Partially supported",
    "overstated":          "Overstated",
    "contradicted":        "Contradicted",
    "cannot determine":    "Cannot determine",
    "can't tell":          "Cannot determine",
    "not found in source": "Cannot determine",
}

ALL_VERDICTS = [
    "Supported",
    "Partially supported",
    "Overstated",
    "Contradicted",
    "Cannot determine",
]


def normalise_label(label: str) -> str:
    return LABEL_MAP.get(label.strip().lower(), label.strip())


async def run_case(client: httpx.AsyncClient, case: dict) -> dict:
    start = time.monotonic()
    result = {
        "id":              case["id"],
        "category":        case["category"],
        "claim":           case["claim"],
        "source":          case["source"],
        "expected":        normalise_label(case["expected_verdict"]),
        "actual_verdict":  None,
        "quote_verified":  None,
        "fetch_error":     None,
        "latency_s":       None,
        "error":           None,
        "match":           False,
    }

    try:
        resp = await client.post(
            f"{BASE_URL}/check",
            json={"claim": case["claim"], "source_url": case["source"]},
        )
        resp.raise_for_status()
        data = resp.json()
        result["actual_verdict"] = data.get("verdict")
        result["quote_verified"] = data.get("quote_verified")
        result["fetch_error"]    = data.get("fetch_error")
        result["match"] = result["actual_verdict"] == result["expected"]
    except httpx.HTTPStatusError as exc:
        result["error"] = f"HTTP {exc.response.status_code}: {exc.response.text[:200]}"
    except Exception as exc:
        result["error"] = str(exc)

    result["latency_s"] = round(time.monotonic() - start, 1)
    return result


async def main() -> None:
    with open(CLAIMS_FILE, encoding="utf-8") as f:
        cases = json.load(f)

    print(f"Running {len(cases)} evaluation cases against {BASE_URL}")
    print("This will make real API calls and may take several minutes.\n")

    results = []
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        for i, case in enumerate(cases, 1):
            print(f"  [{i:>2}/{len(cases)}] {case['id']} ({case['category']})...", end=" ", flush=True)
            r = await run_case(client, case)
            results.append(r)
            status = "OK " if r["match"] else ("ERR" if r["error"] else "MISS")
            print(f"{status}  expected={r['expected']:22s} actual={r['actual_verdict'] or r['error'] or '—'}")

    # Save full results
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull results saved to {RESULTS_FILE}\n")

    # Summary
    total = len(results)
    errors = [r for r in results if r["error"]]
    matches = [r for r in results if r["match"]]
    misses  = [r for r in results if not r["match"] and not r["error"]]

    print("=" * 60)
    print(f"  TOTAL CASES : {total}")
    print(f"  API ERRORS  : {len(errors)}")
    print(f"  CORRECT     : {len(matches)}")
    print(f"  WRONG       : {len(misses)}")
    evaluable = total - len(errors)
    if evaluable:
        acc = len(matches) / evaluable * 100
        print(f"  ACCURACY    : {acc:.0f}% ({len(matches)}/{evaluable} evaluable)")
    print("=" * 60)

    # Confusion table (expected rows × actual columns)
    print("\nConfusion table (rows=expected, cols=actual):\n")
    short = {
        "Supported":           "Supp",
        "Partially supported": "Part",
        "Overstated":          "Over",
        "Contradicted":        "Cont",
        "Cannot determine":    "Cant",
    }
    hdrs = list(short.values()) + ["ERR"]
    print(f"{'':12s}", end="")
    for h in hdrs:
        print(f"{h:>6}", end="")
    print()

    for exp in ALL_VERDICTS:
        row = [r for r in results if r["expected"] == exp]
        if not row:
            continue
        print(f"{short[exp]:12s}", end="")
        for act in ALL_VERDICTS:
            count = sum(1 for r in row if r["actual_verdict"] == act)
            print(f"{count:>6}", end="")
        err_count = sum(1 for r in row if r["error"])
        print(f"{err_count:>6}")

    # Failures detail
    failures = [r for r in results if not r["match"]]
    if failures:
        print(f"\n--- Failures ({len(failures)}) ---")
        for r in failures:
            print(f"  {r['id']} [{r['category']}]")
            print(f"    expected : {r['expected']}")
            print(f"    actual   : {r['actual_verdict'] or '—'}")
            if r["error"]:
                print(f"    error    : {r['error']}")
            if r["fetch_error"]:
                print(f"    fetch_err: {r['fetch_error']}")
            print()


if __name__ == "__main__":
    asyncio.run(main())
