"""
Report rendering.

Produces two outputs from a FullReport:
  1. A plain-text summary suitable for stdout / logging
  2. A JSON artifact with everything machine-readable for downstream tooling

The text summary is designed to mirror the structure you'd want on a
customer-facing comparison slide: headline hallucination rate, then
precision/recall, then per-domain breakdown.
"""

from __future__ import annotations
import json
from metrics import FullReport, BinaryMetrics


def _fmt_pct(x: float) -> str:
    return f"{x * 100:5.1f}%"


def _fmt_metrics_line(m: BinaryMetrics) -> str:
    return (
        f"  n={m.n:<5d} "
        f"acc={_fmt_pct(m.accuracy)}  "
        f"P={_fmt_pct(m.precision)}  "
        f"R={_fmt_pct(m.recall)}  "
        f"F1={_fmt_pct(m.f1)}  "
        f"halluc_rate={_fmt_pct(m.hallucination_rate)}"
    )


def render_text(report: FullReport) -> str:
    lines = []
    lines.append("=" * 72)
    lines.append("HHEM EVALUATION — COMPARISON REPORT")
    lines.append("=" * 72)
    lines.append("")
    lines.append("Positive class = hallucinated (label 1).")
    lines.append("")

    lines.append("── vs HUMAN GROUND TRUTH ────────────────────────────────────────────")
    lines.append(f"HHEM-2.1-Open (leaderboard judge):")
    lines.append(_fmt_metrics_line(report.ground_vs_hhem))
    lines.append(f"  Cohen's κ vs ground truth: {report.kappa_ground_hhem:.3f}")
    lines.append("")
    lines.append(f"YOUR SYSTEM:")
    lines.append(_fmt_metrics_line(report.ground_vs_yours))
    lines.append(f"  Cohen's κ vs ground truth: {report.kappa_ground_yours:.3f}")
    lines.append("")

    lines.append("── vs HHEM (leaderboard-comparability check) ────────────────────────")
    lines.append("How often does your system agree with the Vectara leaderboard judge?")
    lines.append(_fmt_metrics_line(report.hhem_vs_yours))
    lines.append(f"  Cohen's κ vs HHEM: {report.kappa_hhem_yours:.3f}")
    lines.append("")

    lines.append("── BY DOMAIN ────────────────────────────────────────────────────────")
    for domain, stats in report.by_domain.items():
        lines.append(f"  [{domain}]  n={stats['n']}")
        y = stats["yours"]
        h = stats["hhem"]
        lines.append(
            f"    yours: P={_fmt_pct(y['precision'])} R={_fmt_pct(y['recall'])} "
            f"F1={_fmt_pct(y['f1'])}  rate={_fmt_pct(y['hallucination_rate'])}"
        )
        lines.append(
            f"    hhem : P={_fmt_pct(h['precision'])} R={_fmt_pct(h['recall'])} "
            f"F1={_fmt_pct(h['f1'])}  rate={_fmt_pct(h['hallucination_rate'])}"
        )
    lines.append("")

    # Interpretation notes — these are the sentences you actually pitch with.
    lines.append("── INTERPRETATION ───────────────────────────────────────────────────")
    gy = report.ground_vs_yours
    gh = report.ground_vs_hhem
    hy = report.hhem_vs_yours

    if gy.recall >= gh.recall:
        lines.append(
            f"✓ Your system catches {_fmt_pct(gy.recall)} of real hallucinations "
            f"vs HHEM's {_fmt_pct(gh.recall)} — higher recall is the safety-critical win."
        )
    else:
        lines.append(
            f"⚠ Your recall ({_fmt_pct(gy.recall)}) is below HHEM's "
            f"({_fmt_pct(gh.recall)}). You're letting hallucinations through."
        )

    if gy.precision >= gh.precision:
        lines.append(
            f"✓ Precision {_fmt_pct(gy.precision)} vs HHEM's {_fmt_pct(gh.precision)} "
            "— when you flag, you're right more often, so reviewer overhead is lower."
        )
    else:
        lines.append(
            f"⚠ Precision {_fmt_pct(gy.precision)} below HHEM's "
            f"({_fmt_pct(gh.precision)}). You're over-flagging, creating review burden."
        )

    lines.append(
        f"Agreement with HHEM (κ={report.kappa_hhem_yours:.2f}): your numbers are "
        f"{'directly' if report.kappa_hhem_yours > 0.6 else 'partially'} "
        "comparable to Vectara-leaderboard-scored systems."
    )

    lines.append("")
    lines.append("=" * 72)
    return "\n".join(lines)


def render_json(report: FullReport, per_item_records: list[dict]) -> str:
    return json.dumps(
        {
            "summary": report.to_dict(),
            "per_item": per_item_records,
        },
        indent=2,
    )
