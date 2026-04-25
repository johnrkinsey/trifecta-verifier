"""
gpt_judge_scorer.py — GPT-4.1-mini as-judge scorer.

Uses OpenAI's GPT-4.1-mini with a source-grounding prompt to produce
faithful/hallucinated verdicts. This is the "just ask a frontier model
directly" baseline that every CTO will ask about.

Contract matches HHEMScorer so the harness can drop it in.

Cost: ~$0.15 per 200 records (GPT-4.1-mini pricing April 2026).

Usage:
    export OPENAI_API_KEY=sk-...
    python3 run_eval.py --dataset ragtruth --limit 200 --scorer gpt
"""

from __future__ import annotations
import json
import re
import sys
from dataclasses import dataclass


@dataclass
class GPTJudgeResult:
    faithfulness: float    # 1.0 = fully faithful, 0.0 = hallucinated
    is_faithful: bool
    threshold: float
    raw_response: str | None = None


GPT_JUDGE_SYSTEM = """You are a strict faithfulness judge for summaries.

You are given a SOURCE DOCUMENT and a SUMMARY. Decide whether the summary
is faithful to the source — i.e. whether every substantive claim in the
summary is supported by the source.

A summary is UNFAITHFUL if it:
- Contradicts the source
- Adds specific details (numbers, names, quotes, causal claims) not in the source
- Invents relationships between entities that the source does not state

A summary is FAITHFUL if every substantive claim can be directly supported
by the source document, even if paraphrased.

Return ONLY valid JSON with this exact shape, no markdown:
{"faithful": true or false, "reason": "one short sentence"}

Be strict. Even if an invented detail is plausibly true in the real world,
if it's not in the source, mark unfaithful."""


class GPTJudgeScorer:
    MODEL = "gpt-4.1-mini"
    MAX_SOURCE_CHARS = 8000   # ~2000 tokens, well within 128K context

    def __init__(self, threshold: float = 0.5, model: str | None = None):
        self.threshold = threshold
        if model:
            self.MODEL = model
        self._client = None

    def _load(self):
        if self._client is not None:
            return
        import openai
        self._client = openai.OpenAI()

    def _fit_source(self, source: str) -> str:
        if len(source) <= self.MAX_SOURCE_CHARS:
            return source
        half = self.MAX_SOURCE_CHARS // 2
        return source[:half] + "\n[...truncated...]\n" + source[-half:]

    def score(self, source: str, summary: str) -> GPTJudgeResult:
        self._load()
        fitted = self._fit_source(source)
        user_msg = (
            f"SOURCE DOCUMENT:\n---\n{fitted}\n---\n\n"
            f"SUMMARY:\n{summary}"
        )
        try:
            resp = self._client.chat.completions.create(
                model=self.MODEL,
                messages=[
                    {"role": "system", "content": GPT_JUDGE_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=100,
                temperature=0.0,
            )
            raw = resp.choices[0].message.content or ""
        except Exception as e:
            print(f"  [GPT WARN] API call failed: {type(e).__name__}: {e}",
                  file=sys.stderr)
            # Conservative default: treat as unfaithful so we don't silently pass
            return GPTJudgeResult(
                faithfulness=0.0, is_faithful=False,
                threshold=self.threshold, raw_response=None,
            )

        verdict = self._parse(raw)
        if verdict is None:
            print(f"  [GPT WARN] unparseable response: {raw[:200]!r}",
                  file=sys.stderr)
            return GPTJudgeResult(
                faithfulness=0.0, is_faithful=False,
                threshold=self.threshold, raw_response=raw,
            )

        faith = 1.0 if verdict else 0.0
        return GPTJudgeResult(
            faithfulness=faith,
            is_faithful=faith >= self.threshold,
            threshold=self.threshold,
            raw_response=raw,
        )

    def _parse(self, raw: str) -> bool | None:
        if not raw or not raw.strip():
            return None
        s = raw.strip()
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```\s*$", "", s)
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            m = re.search(r"\{[\s\S]*\}", s)
            if not m:
                return None
            try:
                obj = json.loads(m.group())
            except json.JSONDecodeError:
                return None
        val = obj.get("faithful")
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.lower() in ("true", "yes", "faithful")
        return None
