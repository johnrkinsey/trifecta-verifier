"""
HHEM-2.1-Open scorer.

Wraps vectara/hallucination_evaluation_model from HuggingFace. This is the
open-source variant of the model that powers the Vectara HHEM leaderboard,
so scores you produce here are methodologically comparable to the published
rankings.

HHEM returns a faithfulness probability in [0, 1]. The Vectara leaderboard
convention is to threshold at 0.5: below 0.5 is counted as a hallucination.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable


@dataclass
class HHEMResult:
    faithfulness: float      # raw model output in [0, 1]
    is_faithful: bool        # faithfulness >= threshold
    threshold: float


class HHEMScorer:
    """
    Lazy-loaded wrapper so import-time doesn't pay the model-loading cost.

    Usage:
        scorer = HHEMScorer()
        result = scorer.score(source="...", summary="...")
    """

    MODEL_ID = "vectara/hallucination_evaluation_model"
    MAX_SOURCE_TOKENS = 400

    def __init__(self, threshold: float = 0.5, device: str | None = None):
        self.threshold = threshold
        self.device = device
        self._model = None
        self._tokenizer = None

    def _load(self):
        if self._model is not None:
            return
        # Imported lazily so the eval harness can run metrics-only
        # without requiring torch/transformers for everything.
        from transformers import AutoModelForSequenceClassification, T5TokenizerFast
        import torch

        model = AutoModelForSequenceClassification.from_pretrained(
            self.MODEL_ID, trust_remote_code=True
        )
        if self.device:
            model = model.to(self.device)
        elif torch.cuda.is_available():
            model = model.to("cuda")
        tokenizer = T5TokenizerFast.from_pretrained("t5-base")
        model.eval()
        self._model = model
        self._tokenizer = tokenizer


    def _truncate_source(self, source: str) -> str:
        if not self._tokenizer:
            return source
        tokens = self._tokenizer.encode(source, add_special_tokens=False)
        if len(tokens) <= self.MAX_SOURCE_TOKENS:
            return source
        return self._tokenizer.decode(tokens[:self.MAX_SOURCE_TOKENS], skip_special_tokens=True)

    def score(self, source: str, summary: str) -> HHEMResult:
        self._load()
        source = self._truncate_source(source)
        # HHEM-2.1-Open exposes a predict() method that takes pairs.
        scores = self._model.predict([(source, summary)])
        # predict returns a tensor or list; normalize to float.
        try:
            faith = float(scores[0])
        except TypeError:
            faith = float(scores.item() if hasattr(scores, "item") else scores[0])
        return HHEMResult(
            faithfulness=faith,
            is_faithful=faith >= self.threshold,
            threshold=self.threshold,
        )

    def score_batch(self, pairs: Iterable[tuple[str, str]]) -> list[HHEMResult]:
        self._load()
        pairs = [(self._truncate_source(s), summ) for s, summ in pairs]
        scores = self._model.predict(pairs)
        out = []
        for s in scores:
            f = float(s.item() if hasattr(s, "item") else s)
            out.append(
                HHEMResult(
                    faithfulness=f,
                    is_faithful=f >= self.threshold,
                    threshold=self.threshold,
                )
            )
        return out
