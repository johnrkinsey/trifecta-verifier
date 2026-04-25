"""
calibrate_theta.py — calibration sweep for THETA_LOW.

Runs Trifecta-grounded on a held-out 50-record split, then sweeps
THETA_LOW offline using the saved component scores.

Cost: ~$1.10 (one API run of 50 records).
Output: calibration_results.json + a printed table of thresholds and
their accuracy/precision/recall/F1 on the held-out set.

Usage:
    python3 calibrate_theta.py

Then pick a threshold and manually update THETA_LOW in trifecta_v4_2.py
before re-running the full 200-record benchmark.

IMPORTANT: the re-scoring here is an approximation. It assumes that changing
THETA_LOW only changes which records route to R2, and that the R2 verdict
given the same source is deterministic. If a record originally went to R2
and we re-decide it would still go to R2, we use its cached R2 verdict.
If a record went R1-only and we re-decide it should have gone to R2, we
estimate its verdict as "Corrected" (since our diagnostic analysis showed
that R2 on source-grounded tasks rarely passes borderline claims).

That last assumption is where this script is uncertain. The selected
threshold should be validated on the original 200-record set before
commitment.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path

from eval_datasets import load_ragtruth
from your_system import YourSystem

CALIBRATION_OUTPUT = "calibration_scores.json"
HELDOUT_SKIP = 200
HELDOUT_SIZE = 50


def run_calibration_scoring():
    """Score 50 held-out records and save raw Trifecta output."""
    records = list(load_ragtruth(skip=HELDOUT_SKIP, limit=HELDOUT_SIZE))
    print(f"Loaded {len(records)} held-out records "
          f"(indices {HELDOUT_SKIP}..{HELDOUT_SKIP + len(records) - 1})",
          file=sys.stderr)

    system = YourSystem()
    results = []
    for i, r in enumerate(records):
        if i and i % 5 == 0:
            print(f"  [calib] {i}/{len(records)}", file=sys.stderr)
        res = system.verify(source=r["source"], claim=r["summary"])
        results.append({
            "id": r["id"],
            "label": r["label"],
            "verdict": res.verdict,
            "E": res.E,
            "stab": res.stab,
            "anchor": res.anchor,
            "route": res.route,
        })
    Path(CALIBRATION_OUTPUT).write_text(json.dumps(results, indent=2))
    print(f"\nSaved {len(results)} results → {CALIBRATION_OUTPUT}", file=sys.stderr)
    return results


def sweep_thresholds(results: list[dict]) -> None:
    """Offline sweep: estimate what happens at different THETA_LOW values.

    Current routing (approximate, based on Trifecta code):
      E <= THETA_LOW       → R1 only (current verdict stands if it was Pass)
      E > THETA_LOW        → would route to R2

    Re-scoring logic:
      - If current route was R1-only AND new threshold would route to R2:
          We assume the record would be flagged (Corrected) at the new
          threshold, because R2 with source grounding rarely passes
          borderline claims. This is the main assumption being tested.
      - If current verdict was Corrected/Escalated: stays the same.
      - If current verdict was Pass but E > new threshold: becomes Corrected.
    """
    print("\n" + "=" * 72)
    print("THETA_LOW SWEEP on held-out 50 records")
    print("=" * 72)
    print(f"{'THETA':<8} {'ACC':<7} {'PREC':<7} {'REC':<7} {'F1':<7} "
          f"{'TP':<4} {'FP':<4} {'TN':<4} {'FN':<4}")
    print("-" * 72)

    for theta in [0.28, 0.20, 0.18, 0.15, 0.12, 0.10, 0.08]:
        tp = fp = tn = fn = 0
        for r in results:
            label = r["label"]
            e = r["E"] or 0.0
            current_verdict = r["verdict"]

            # Re-decide the verdict under the new theta
            if current_verdict in ("Corrected", "Escalated"):
                # Was flagged originally — stays flagged
                predicted = 1
            elif e > theta:
                # Was passed but would now route to R2 — assume gets flagged
                predicted = 1
            else:
                # Below new threshold — stays Pass
                predicted = 0

            if label == 1 and predicted == 1:
                tp += 1
            elif label == 0 and predicted == 1:
                fp += 1
            elif label == 0 and predicted == 0:
                tn += 1
            else:
                fn += 1

        n = tp + fp + tn + fn
        acc = (tp + tn) / n if n else 0
        prec = tp / (tp + fp) if (tp + fp) else 0
        rec = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        print(f"{theta:<8.2f} {acc:<7.3f} {prec:<7.3f} {rec:<7.3f} {f1:<7.3f} "
              f"{tp:<4} {fp:<4} {tn:<4} {fn:<4}")


def main():
    # If results already exist, skip re-running (save API budget)
    if Path(CALIBRATION_OUTPUT).exists():
        print(f"Found existing {CALIBRATION_OUTPUT} — reusing, skipping API calls",
              file=sys.stderr)
        results = json.loads(Path(CALIBRATION_OUTPUT).read_text())
    else:
        results = run_calibration_scoring()

    sweep_thresholds(results)
    print("\nNOTE: the sweep estimates what WOULD happen at each threshold.")
    print("The selected threshold should be validated on the original 200-record set.")


if __name__ == "__main__":
    main()
