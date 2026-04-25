"""
your_system.py — bridge between the HHEM eval harness and
Trifecta V4.2 (source-grounded variant).

This calls trifecta_v4_2_grounded.run_trifecta_grounded(claim, source_context)
and maps its KillSheet.status ("Pass"/"Corrected"/"Escalated") into the
SystemOutput shape the harness expects.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

Verdict = Literal["Pass", "Corrected", "Escalated"]


@dataclass
class SystemOutput:
    verdict: Verdict
    E: float | None = None
    stab: float | None = None
    anchor: float | None = None
    route: str | None = None
    reason: str | None = None


class YourSystem:
    def __init__(self, config: dict | None = None):
        self.config = config or {}
        # Import is lazy so the harness can load this file without Trifecta's
        # dependencies (anthropic, sentence-transformers) being available.
        self._run = None

    def _lazy_import(self):
        if self._run is not None:
            return
        from trifecta_v4_2_grounded import run_trifecta_grounded
        self._run = run_trifecta_grounded

    def verify(self, source: str, claim: str) -> SystemOutput:
        self._lazy_import()
        # Trifecta will verify whether `claim` (the summary) is supported by
        # `source` (the RAGTruth article). Verbose off so stdout stays clean
        # for the harness progress logs.
        ks = self._run(
            claim=claim,
            source_context=source,
            verbose=False,
        )
        return SystemOutput(
            verdict=ks.status,
            E=ks.error_score_E,
            stab=ks.stability_score,
            anchor=ks.anchoring_score,
            route=ks.regime_path,
            reason=(ks.final_output[:200] if ks.final_output else None),
        )


def verdict_to_binary_hallucinated(verdict: Verdict) -> bool:
    """True if flagged as not faithful (Corrected or Escalated)."""
    return verdict in ("Corrected", "Escalated")
