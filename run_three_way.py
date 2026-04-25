"""
run_three_way.py — runs all three systems on the same records and
reports how Trifecta compares to both HHEM AND GPT-judge.

This is the comparison a CTO will ask to see. It answers:
  - Is Trifecta better than HHEM (a free encoder baseline)? [already yes]
  - Is Trifecta better than just asking GPT-4.1-mini directly?

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    export OPENAI_API_KEY=sk-...
    python3 run_three_way.py --limit 200 --out three_way_results.json

Cost for 200 records with THETA_LOW_OVERRIDE=0.15:
  - HHEM:     local, free
  - GPT:      ~$0.15
  - Trifecta: ~$4.50
  Total:      ~$4.65
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

from eval_datasets import load_ragtruth
from metrics import binary_metrics, cohen_kappa


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--out", default="three_way_results.json")
    p.add_argument("--gpt-model", default="gpt-4.1-mini")
    p.add_argument("--skip-hhem", action="store_true")
    p.add_argument("--skip-gpt", action="store_true")
    p.add_argument("--skip-trifecta", action="store_true")
    return p.parse_args()


def load_records(limit: int, skip: int) -> list[dict]:
    return list(load_ragtruth(limit=limit, skip=skip))


def score_hhem(records: list[dict]) -> list[dict]:
    from hhem_scorer import HHEMScorer
    scorer = HHEMScorer(threshold=0.5)
    out = []
    t0 = time.time()
    for i, r in enumerate(records):
        if i and i % 25 == 0:
            rate = i / max(time.time() - t0, 0.01)
            print(f"  [HHEM] {i}/{len(records)} ({rate:.1f}/s)", file=sys.stderr)
        try:
            res = scorer.score(source=r["source"], summary=r["summary"])
            out.append({
                "faithfulness": res.faithfulness,
                "is_hallucinated": 0 if res.is_faithful else 1,
            })
        except Exception as e:
            print(f"  [HHEM WARN] {r['id']}: {type(e).__name__}: {e}",
                  file=sys.stderr)
            out.append({"faithfulness": None, "is_hallucinated": 0,
                        "error": str(e)})
    return out


def score_gpt(records: list[dict], model: str) -> list[dict]:
    from gpt_judge_scorer import GPTJudgeScorer
    scorer = GPTJudgeScorer(model=model)
    out = []
    t0 = time.time()
    for i, r in enumerate(records):
        if i and i % 25 == 0:
            rate = i / max(time.time() - t0, 0.01)
            print(f"  [GPT] {i}/{len(records)} ({rate:.1f}/s)", file=sys.stderr)
        res = scorer.score(source=r["source"], summary=r["summary"])
        out.append({
            "faithfulness": res.faithfulness,
            "is_hallucinated": 0 if res.is_faithful else 1,
        })
    return out


def score_trifecta(records: list[dict]) -> list[dict]:
    from your_system import YourSystem, verdict_to_binary_hallucinated
    system = YourSystem()
    out = []
    t0 = time.time()
    for i, r in enumerate(records):
        if i and i % 10 == 0:
            rate = i / max(time.time() - t0, 0.01)
            print(f"  [Trifecta] {i}/{len(records)} ({rate:.2f}/s)",
                  file=sys.stderr)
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
        except Exception as e:
            print(f"  [Trifecta WARN] {r['id']}: {type(e).__name__}: {e}",
                  file=sys.stderr)
            out.append({"verdict": "Escalated", "is_hallucinated": 1,
                        "error": str(e)})
    return out


def main():
    args = parse_args()
    records = load_records(args.limit, args.skip)
    print(f"[setup] Loaded {len(records)} records", file=sys.stderr)
    labels = [r["label"] for r in records]

    # Report on env vars
    if not os.environ.get("THETA_LOW_OVERRIDE"):
        print("[warn] THETA_LOW_OVERRIDE not set — Trifecta will use "
              "default theta=0.28", file=sys.stderr)

    hhem_results = []
    if not args.skip_hhem:
        print("[1/3] Scoring with HHEM", file=sys.stderr)
        hhem_results = score_hhem(records)
    else:
        hhem_results = [{"is_hallucinated": 0} for _ in records]

    gpt_results = []
    if not args.skip_gpt:
        print(f"[2/3] Scoring with GPT-judge ({args.gpt_model})", file=sys.stderr)
        gpt_results = score_gpt(records, args.gpt_model)
    else:
        gpt_results = [{"is_hallucinated": 0} for _ in records]

    trifecta_results = []
    if not args.skip_trifecta:
        print("[3/3] Scoring with Trifecta", file=sys.stderr)
        trifecta_results = score_trifecta(records)
    else:
        trifecta_results = [{"is_hallucinated": 0} for _ in records]

    # Metrics vs ground truth
    hhem_preds = [r["is_hallucinated"] for r in hhem_results]
    gpt_preds = [r["is_hallucinated"] for r in gpt_results]
    tri_preds = [r["is_hallucinated"] for r in trifecta_results]

    m_hhem = binary_metrics("HHEM", labels, hhem_preds)
    m_gpt = binary_metrics("GPT-judge", labels, gpt_preds)
    m_tri = binary_metrics("Trifecta", labels, tri_preds)

    k_hhem = cohen_kappa(labels, hhem_preds)
    k_gpt = cohen_kappa(labels, gpt_preds)
    k_tri = cohen_kappa(labels, tri_preds)

    # Print report
    print("\n" + "=" * 76)
    print(f"THREE-WAY COMPARISON on {len(records)} RAGTruth records")
    print("=" * 76)
    print(f"{'System':<15} {'ACC':<7} {'PREC':<7} {'REC':<7} {'F1':<7} "
          f"{'κ':<7} {'rate':<7}")
    print("-" * 76)
    for m, k in [(m_hhem, k_hhem), (m_gpt, k_gpt), (m_tri, k_tri)]:
        print(f"{m.name:<15} {m.accuracy:<7.3f} {m.precision:<7.3f} "
              f"{m.recall:<7.3f} {m.f1:<7.3f} {k:<7.3f} "
              f"{m.hallucination_rate:<7.3f}")
    print()

    # Head-to-head winners
    print("Head-to-head (Trifecta vs each baseline):")
    for m, label in [(m_hhem, "HHEM"), (m_gpt, "GPT-judge")]:
        wins = []
        if m_tri.accuracy > m.accuracy:  wins.append(f"acc +{(m_tri.accuracy-m.accuracy)*100:.1f}pp")
        if m_tri.precision > m.precision: wins.append(f"prec +{(m_tri.precision-m.precision)*100:.1f}pp")
        if m_tri.recall > m.recall:      wins.append(f"rec +{(m_tri.recall-m.recall)*100:.1f}pp")
        if m_tri.f1 > m.f1:               wins.append(f"F1 +{(m_tri.f1-m.f1)*100:.1f}pp")
        if wins:
            print(f"  Trifecta beats {label} on: {', '.join(wins)}")
        else:
            print(f"  Trifecta does NOT beat {label} on any metric.")

    # Save full artifact
    per_item = []
    for rec, h, g, t in zip(records, hhem_results, gpt_results, trifecta_results):
        per_item.append({
            "id": rec["id"],
            "label": rec["label"],
            "hhem": h,
            "gpt": g,
            "trifecta": t,
        })
    Path(args.out).write_text(json.dumps({
        "summary": {
            "n": len(records),
            "hhem": m_hhem.to_dict() | {"kappa": k_hhem},
            "gpt": m_gpt.to_dict() | {"kappa": k_gpt},
            "trifecta": m_tri.to_dict() | {"kappa": k_tri},
        },
        "per_item": per_item,
    }, indent=2))
    print(f"\nFull artifact → {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
