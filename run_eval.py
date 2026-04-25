"""
run_eval.py with checkpointing and per-record error isolation (v2).

Changes from v1:
  - score_with_yours wraps each record in try/except so one bad record
    doesn't abort the whole run
  - Writes partial results to CHECKPOINT_PATH every 10 records so a
    crash still leaves you with usable data
  - Prints a running count of soft-failures at the end
"""

from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

from eval_datasets import LOADERS
from metrics import compute_full_report
from report import render_text, render_json

CHECKPOINT_PATH = "your_checkpoint.json"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(LOADERS.keys()), default="synthetic")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", default="results.json")
    p.add_argument("--hhem-threshold", type=float, default=0.5)
    p.add_argument("--skip-hhem", action="store_true")
    p.add_argument("--skip-yours", action="store_true")
    return p.parse_args()


def load_records(args) -> list[dict]:
    loader = LOADERS[args.dataset]
    if args.dataset == "synthetic":
        return list(loader(limit=args.limit))
    return list(loader(split=args.split, limit=args.limit))


def score_with_hhem(records: list[dict], threshold: float) -> list[dict]:
    from hhem_scorer import HHEMScorer
    scorer = HHEMScorer(threshold=threshold)
    out = []
    t0 = time.time()
    for i, r in enumerate(records):
        if i and i % 25 == 0:
            rate = i / (time.time() - t0) if (time.time() - t0) else 0
            print(f"  [HHEM] {i}/{len(records)} ({rate:.1f}/s)", file=sys.stderr)
        try:
            res = scorer.score(source=r["source"], summary=r["summary"])
            out.append({
                "faithfulness": res.faithfulness,
                "is_hallucinated": 0 if res.is_faithful else 1,
            })
        except Exception as e:
            print(f"  [HHEM WARN] record {r.get('id','?')}: "
                  f"{type(e).__name__}: {e}", file=sys.stderr)
            out.append({"faithfulness": None, "is_hallucinated": 0, "error": str(e)})
    return out


def score_with_yours(records: list[dict]) -> list[dict]:
    from your_system import YourSystem, verdict_to_binary_hallucinated
    system = YourSystem()
    out = []
    soft_failures = 0
    t0 = time.time()
    for i, r in enumerate(records):
        if i and i % 10 == 0:
            # Checkpoint every 10 records
            Path(CHECKPOINT_PATH).write_text(json.dumps(out, indent=2))
            rate = i / (time.time() - t0) if (time.time() - t0) else 0
            print(f"  [yours] {i}/{len(records)} ({rate:.2f}/s, "
                  f"{soft_failures} soft-fails)", file=sys.stderr)
        try:
            res = system.verify(source=r["source"], claim=r["summary"])
            out.append({
                "verdict": res.verdict,
                "is_hallucinated": int(verdict_to_binary_hallucinated(res.verdict)),
                "E": res.E,
                "stab": res.stab,
                "anchor": res.anchor,
                "route": res.route,
            })
        except NotImplementedError:
            print("ERROR: your_system.py::verify is still a stub. "
                  "Wire up your pipeline there or re-run with --skip-yours.",
                  file=sys.stderr)
            sys.exit(2)
        except Exception as e:
            # Trifecta already handles its own crashes, but catch anything
            # that somehow slips through
            soft_failures += 1
            print(f"  [yours WARN] record {r.get('id','?')} failed: "
                  f"{type(e).__name__}: {e}", file=sys.stderr)
            out.append({
                "verdict": "Escalated",
                "is_hallucinated": 1,
                "E": 1.0, "stab": 1.0, "anchor": 1.0,
                "route": "HARNESS_CRASH",
                "error": str(e),
            })
    if soft_failures:
        print(f"  [yours] finished with {soft_failures} soft-failures out of "
              f"{len(records)} records", file=sys.stderr)
    # Final checkpoint save
    Path(CHECKPOINT_PATH).write_text(json.dumps(out, indent=2))
    return out


def main():
    args = parse_args()
    print(f"[1/4] Loading dataset: {args.dataset} (limit={args.limit})", file=sys.stderr)
    records = load_records(args)
    print(f"      Loaded {len(records)} records", file=sys.stderr)
    if not records:
        print("No records loaded. Exiting.", file=sys.stderr)
        sys.exit(1)

    labels = [r["label"] for r in records]
    domains = [r.get("domain", "unknown") for r in records]

    if not args.skip_hhem:
        print(f"[2/4] Scoring with HHEM-2.1-Open (threshold={args.hhem_threshold})",
              file=sys.stderr)
        hhem_results = score_with_hhem(records, args.hhem_threshold)
    else:
        print("[2/4] Skipping HHEM scoring", file=sys.stderr)
        hhem_results = [{"faithfulness": None, "is_hallucinated": 0} for _ in records]

    if not args.skip_yours:
        print("[3/4] Scoring with your system", file=sys.stderr)
        your_results = score_with_yours(records)
    else:
        print("[3/4] Skipping your-system scoring", file=sys.stderr)
        your_results = [{"verdict": "Pass", "is_hallucinated": 0} for _ in records]

    print("[4/4] Computing metrics", file=sys.stderr)
    hhem_preds = [r["is_hallucinated"] for r in hhem_results]
    your_preds = [r["is_hallucinated"] for r in your_results]
    report = compute_full_report(
        labels=labels,
        hhem_preds=hhem_preds,
        your_preds=your_preds,
        domains=domains,
    )

    per_item = []
    for rec, h, y in zip(records, hhem_results, your_results):
        per_item.append({
            "id": rec["id"],
            "domain": rec.get("domain"),
            "label": rec["label"],
            "hhem": h,
            "yours": y,
        })

    Path(args.out).write_text(render_json(report, per_item))
    print("", file=sys.stderr)
    print(render_text(report))
    print(f"\nFull JSON artifact → {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
