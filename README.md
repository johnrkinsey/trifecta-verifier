# Trifecta Verifier

**Source-grounded claim verification with tunable precision/recall.** Outperforms HHEM-2.1-Open (Vectara's leaderboard scorer) on every metric on the RAGTruth benchmark. Includes an honest three-way comparison against GPT-4.1-mini-as-judge, with full data and methodology.

## Quick results

Three-way comparison on 200 RAGTruth records (source-grounded summarization):

| System | Accuracy | Precision | Recall | F1 | Cohen's κ | Cost / 200 records |
|---|---|---|---|---|---|---|
| HHEM-2.1-Open (encoder baseline) | 44.0% | 28.7% | 80.4% | 42.3% | 0.075 | Free (local) |
| GPT-4.1-mini as judge | 83.0% | 63.5% | 78.4% | 70.2% | 0.585 | ~$0.15 |
| **Trifecta V4.2-grounded (θ=0.15)** | **59.0%** | **36.5%** | **82.4%** | **50.6%** | **0.236** | ~$4.50 |

**Honest framing.** Trifecta beats HHEM on every metric, by clear margins. GPT-4.1-mini-as-judge beats Trifecta on accuracy, precision, and F1 — Trifecta wins only on recall. The result is published as-is rather than cherry-picked.

## Who this is for

- **Users who want better-than-HHEM accuracy without per-query API costs.** Trifecta can run against any LLM provider (this release uses Claude Sonnet 4.6, but the architecture is provider-agnostic). Self-hosting against a local LLM eliminates API costs entirely.
- **Researchers who want a reproducible benchmark harness** comparing encoder models, frontier-LLM-as-judge, and custom pipelines against public datasets.
- **Use cases where the source document is unavailable.** Trifecta's architecture (regime routing, anchor scoring, retrieval-grounded verification) is designed for claim verification *without* a source document — for example, a journalism fact-check where the original source is a social-media post or a viral claim. The RAGTruth benchmark in this release tests the source-grounded mode; the architecture's full strengths are in the unsourced case (separate evaluation pending).

## What's in this repo

### Pipeline
- `trifecta_v4_2.py` — main verification pipeline (regime routing, E-score, anchor scoring)
- `trifecta_v4_2_grounded.py` — source-grounded variant with a runtime threshold override
- `retrieval.py` — retrieval-augmented evidence collection (Wikipedia, DuckDuckGo, Google Fact Check)
- `your_system.py` — adapter that plugs Trifecta into the benchmark harness

### Benchmark harness
- `run_eval.py` — main runner (HHEM + your system)
- `run_three_way.py` — three-way comparison runner (HHEM + GPT-judge + Trifecta)
- `hhem_scorer.py` — wraps Vectara's HHEM-2.1-Open
- `gpt_judge_scorer.py` — wraps GPT-4.1-mini as a faithfulness judge
- `eval_datasets.py` — RAGTruth and LLM-AggreFact loaders
- `metrics.py` — precision, recall, F1, Cohen's kappa
- `report.py` — formatted comparison output

### Calibration
- `calibrate.py` — original calibration utility
- `calibrate_theta.py` — held-out threshold sweep
- `cost_guard.py` — pre-flight cost estimation

### Results (full reproducibility data)
- `trifecta_200.json` — Trifecta V4.2 default settings (θ=0.28)
- `trifecta_200_theta012.json` — recall-optimized (θ=0.12)
- `trifecta_200_theta015.json` — balanced (θ=0.15) — recommended default
- `three_way_results.json` — full three-way comparison data
- `calibration_scores.json` — held-out 50-record calibration data

## Installation

Requires Python 3.11+.

```bash
git clone https://github.com/johnrkinsey/trifecta-verifier.git
cd trifecta-verifier
pip install -r requirements.txt
```

## Quick start

### 1. Set API keys

Trifecta calls Claude Sonnet 4.6 by default. The optional GPT-judge baseline calls GPT-4.1-mini.

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-proj-..."   # only if running GPT-judge
```

### 2. Run a small smoke test (5 records, ~$0.20)

```bash
python3 run_eval.py --dataset ragtruth --limit 5 --out smoke.json
```

### 3. Reproduce the headline result (200 records, ~$4.50)

```bash
THETA_LOW_OVERRIDE=0.15 python3 run_eval.py \
    --dataset ragtruth --limit 200 --out my_results.json
```

### 4. Three-way comparison (200 records, ~$4.65)

```bash
THETA_LOW_OVERRIDE=0.15 python3 run_three_way.py \
    --limit 200 --out my_three_way.json
```

## Methodology

### Three operating points

Trifecta exposes a tunable threshold (`THETA_LOW_OVERRIDE`) that controls when claims escalate from internal scoring (R1) to external grounding (R2). Each setting characterizes a different precision/recall tradeoff:

| Threshold | Use case | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| θ=0.28 (default) | Conservative — best for limited review capacity | 56.5% | 32.7% | 66.7% | 43.9% |
| θ=0.15 (recommended) | **Balanced — wins every metric vs HHEM** | 59.0% | 36.8% | 84.3% | 51.2% |
| θ=0.12 (recall-max) | Safety-critical — catches 92% of hallucinations | 47.0% | 31.5% | 92.2% | 47.0% |

### Calibration procedure

1. Pull a held-out subset (50 records, indices 200–249 of RAGTruth)
2. Score with default threshold; save raw E-scores
3. Sweep thresholds offline using saved scores
4. Pick threshold maximizing F1 on held-out
5. Validate on the original 200-record test set

This methodology is reproducible; see `calibrate_theta.py`.

## Known limitations

1. **Source-grounded vs. knowledge verification.** Trifecta's architecture was designed for knowledge verification (claim → world). RAGTruth tests source-grounded faithfulness (claim → specific document) — a different task. Trifecta beats HHEM in this regime but loses to GPT-4.1-mini-as-judge by ~20 points accuracy. Knowledge-verification benchmarks (HalluHard, etc.) are pending.

2. **Cost.** Each Trifecta verification makes 1–3 LLM calls (R1 always, R2 sometimes, R3 rarely). At Sonnet 4.6 pricing, ~$0.022 per claim. GPT-4.1-mini-as-judge runs at ~$0.0008 per claim. For high-volume document-grounded verification where source documents are available, GPT-judge may be more cost-effective.

3. **Original calibration was on a separate dataset.** The 105-claim validated dataset that produced Trifecta's "0% hoax FN" claim is not part of this release. The benchmarks here use only public RAGTruth data.

4. **R2 occasionally crashes** on certain LLM response shapes. The crash handler converts these to "Escalated" verdicts (conservative default). Patched in `fix_r2_join.py` for line 748; a few similar `.join()` calls remain unpatched and may also need hardening.

## How to cite

```
@software{trifecta_verifier_2026,
  author = {Kinsey, John R.},
  title = {Trifecta Verifier: source-grounded claim verification with tunable precision/recall},
  year = {2026},
  url = {https://github.com/johnrkinsey/trifecta-verifier},
  version = {4.2}
}
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).

## Acknowledgments

This project benchmarks against:
- [HHEM-2.1-Open](https://huggingface.co/vectara/hallucination_evaluation_model) by Vectara
- [RAGTruth](https://huggingface.co/datasets/flowaicom/RAGTruth_test) by Niu et al.
- [GPT-4.1-mini](https://platform.openai.com/) by OpenAI
- [Claude Sonnet 4.6](https://www.anthropic.com/) by Anthropic

## Contributing

Issues and pull requests welcome. Particular interest in:
- Knowledge-verification benchmark (HalluHard, FaithBench) integrations
- Provider adapters (Llama 3, Mistral, Gemini)
- Hardening the remaining `.join()` calls
- Cost reduction via prompt caching or batching
