"""
Metrics for comparing your system against HHEM against ground truth.

All three are compared pairwise:

    ground truth  <-> HHEM        (how well HHEM itself tracks human labels)
    ground truth  <-> your system (how well YOU track human labels)
    HHEM          <-> your system (agreement with the leaderboard scorer)

Reporting all three is important because Vectara's published numbers use HHEM
as the judge, so agreement-with-HHEM is what maps directly to the leaderboard.
But agreement-with-humans is what actually matters for your customers, and
it's worth showing both.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Sequence


@dataclass
class BinaryMetrics:
    name: str
    n: int
    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    hallucination_rate: float    # fraction predicted positive (for leaderboard comparison)

    def to_dict(self) -> dict:
        return asdict(self)


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def binary_metrics(
    name: str,
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> BinaryMetrics:
    """
    Positive class = hallucinated (label 1).
    Precision: of claims we flagged, how many were actually hallucinated.
    Recall:    of actual hallucinations, how many did we catch.
    Hallucination rate: fraction of y_pred that are positive (this is the
                        number Vectara publishes on the leaderboard).
    """
    assert len(y_true) == len(y_pred), "length mismatch"
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    n = len(y_true)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return BinaryMetrics(
        name=name,
        n=n,
        tp=tp, fp=fp, tn=tn, fn=fn,
        accuracy=_safe_div(tp + tn, n),
        precision=precision,
        recall=recall,
        f1=_safe_div(2 * precision * recall, precision + recall),
        hallucination_rate=_safe_div(sum(y_pred), n),
    )


def agreement(y_a: Sequence[int], y_b: Sequence[int]) -> float:
    """Raw agreement between two labelers (what Vectara would see comparing systems)."""
    assert len(y_a) == len(y_b)
    if not y_a:
        return 0.0
    return sum(1 for a, b in zip(y_a, y_b) if a == b) / len(y_a)


def cohen_kappa(y_a: Sequence[int], y_b: Sequence[int]) -> float:
    """
    Cohen's kappa — agreement adjusted for chance. More honest than raw
    agreement when classes are imbalanced (as hallucination data usually is).
    """
    assert len(y_a) == len(y_b)
    n = len(y_a)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(y_a, y_b) if a == b) / n
    pa1 = sum(y_a) / n
    pb1 = sum(y_b) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return _safe_div(po - pe, 1 - pe)


@dataclass
class FullReport:
    ground_vs_hhem: BinaryMetrics
    ground_vs_yours: BinaryMetrics
    hhem_vs_yours: BinaryMetrics
    kappa_ground_hhem: float
    kappa_ground_yours: float
    kappa_hhem_yours: float
    by_domain: dict          # domain -> {"yours": BinaryMetrics.to_dict(), "hhem": ...}

    def to_dict(self) -> dict:
        return {
            "ground_vs_hhem": self.ground_vs_hhem.to_dict(),
            "ground_vs_yours": self.ground_vs_yours.to_dict(),
            "hhem_vs_yours": self.hhem_vs_yours.to_dict(),
            "kappa_ground_hhem": self.kappa_ground_hhem,
            "kappa_ground_yours": self.kappa_ground_yours,
            "kappa_hhem_yours": self.kappa_hhem_yours,
            "by_domain": self.by_domain,
        }


def compute_full_report(
    labels: Sequence[int],
    hhem_preds: Sequence[int],
    your_preds: Sequence[int],
    domains: Sequence[str],
) -> FullReport:
    by_domain: dict = {}
    unique_domains = sorted(set(domains))
    for d in unique_domains:
        idx = [i for i, dom in enumerate(domains) if dom == d]
        if not idx:
            continue
        y_true = [labels[i] for i in idx]
        y_h = [hhem_preds[i] for i in idx]
        y_u = [your_preds[i] for i in idx]
        by_domain[d] = {
            "n": len(idx),
            "yours": binary_metrics(f"yours/{d}", y_true, y_u).to_dict(),
            "hhem":  binary_metrics(f"hhem/{d}",  y_true, y_h).to_dict(),
        }

    return FullReport(
        ground_vs_hhem=binary_metrics("ground↔HHEM", labels, hhem_preds),
        ground_vs_yours=binary_metrics("ground↔yours", labels, your_preds),
        hhem_vs_yours=binary_metrics("HHEM↔yours", hhem_preds, your_preds),
        kappa_ground_hhem=cohen_kappa(labels, hhem_preds),
        kappa_ground_yours=cohen_kappa(labels, your_preds),
        kappa_hhem_yours=cohen_kappa(hhem_preds, your_preds),
        by_domain=by_domain,
    )
