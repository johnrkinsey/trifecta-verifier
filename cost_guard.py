"""
Cost guard for Trifecta-grounded RAGTruth evaluation.

Bails the run before any API calls if the projected spend exceeds the cap.
This is a safety rail, not a precise meter — it pads estimates by ~20%.

Usage at top of a run script:

    from cost_guard import check_or_abort
    check_or_abort(n_records=200, max_usd=8.0)
"""

from __future__ import annotations
import sys

# Sonnet 4.6 pricing, April 2026
INPUT_PER_MTOK_USD = 3.0
OUTPUT_PER_MTOK_USD = 15.0

# Trifecta per-claim usage estimates (source-grounded mode)
# Based on 2.5 avg LLM calls per claim, each with ~2000 tokens in, ~200 tokens out
AVG_CALLS_PER_CLAIM = 2.5
AVG_INPUT_TOKENS_PER_CALL = 2000
AVG_OUTPUT_TOKENS_PER_CALL = 250

# Padding factor for safety
SAFETY_PADDING = 1.2


def estimate_usd(n_records: int) -> float:
    calls = n_records * AVG_CALLS_PER_CLAIM
    input_cost = (calls * AVG_INPUT_TOKENS_PER_CALL / 1_000_000) * INPUT_PER_MTOK_USD
    output_cost = (calls * AVG_OUTPUT_TOKENS_PER_CALL / 1_000_000) * OUTPUT_PER_MTOK_USD
    return (input_cost + output_cost) * SAFETY_PADDING


def check_or_abort(n_records: int, max_usd: float = 8.0) -> None:
    est = estimate_usd(n_records)
    print(f"[cost guard] Projected spend for {n_records} records: ~${est:.2f}",
          file=sys.stderr)
    print(f"[cost guard] Hard cap: ${max_usd:.2f}", file=sys.stderr)
    if est > max_usd:
        print(f"[cost guard] ABORT: estimate exceeds cap. Reduce --limit.",
              file=sys.stderr)
        sys.exit(1)
    print(f"[cost guard] OK — proceeding.", file=sys.stderr)
