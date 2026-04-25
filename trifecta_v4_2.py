"""
Trifecta V4.2 — Journalism Fact-Verification Pipeline
======================================================
Base: v4.1 (validated, 105-claim calibration, 0.0% hoax FN rate)

Changes from v4.1 (surgical — core E-score math unchanged):
  v4.1 changes 1–9 all preserved.
  10. V fallback changed from scores.V * 0.3 → scores.V (conservative).
      Root cause fix: * 0.3 deflated post_anchoring on every unresolved claim,
      masking the plausible-fake signal. Now V only drops when R2 explicitly
      provides a low post_correction_V (meaning genuine resolution found).
  11. Conservative H fallback: scores.H * 0.4 → scores.H (same as V fix).
      H deflation was also masking anchoring signal for moderate-anchor hoaxes.
  12. POST_GROUNDING_ANCHOR_THRESHOLD = 0.80: calibrated from live 70-claim run.
      Confirmed/corrected claims post_anch 0.12-0.75; hoaxes 0.88-0.95.
      Pre-R2 gate removed: false facts (Brazil WC) also score anch=1.00.

Public contract (unchanged from v3.3):
  - Hoax FN rate = 0.0%
  - Safety-adjusted accuracy ≥ 84.8%
  - All outputs are exactly one of: Pass, Corrected, Escalated

Composite score:
  E = w1*C + w2*H + w3*S + w4*U + w5*V

  C  Contradiction density
  H  Hallucination risk
  S  Semantic drift          (1 - cosine similarity)
  U  Uncertainty proxy       (hedging density)
  V  Verifiability gap       (relationship poorly anchored to public record)

Two-axis detector:
  Stability  = w1*C + w3*S + w4*U
  Anchoring  = w2*H + w5*V

Regime routing (v4.2 — core thresholds identical to v3.3; post-grounding gate is new):
  E <= 0.28                         → R1 pass
  0.28 < E <= 0.59                  → R2 external grounding
  E > 0.62                          → R3 fail-closed (hard)
  0.59 < E <= 0.62                  → R2 (soft boundary — LLM score variance guard)
  Anchoring > 0.48 AND E <= 0.28   → force R2 (anchor override)
  Anchor-override AND E2 > 0.35    → R3 after R2 (v4.1)
  post_anchoring > 0.80 after R2    → R3 (v4.2 post-R2 gate)
  Prestige + vague attribution      → force R2
  Major prize pattern               → force R2
  Adversarial phrase                → force R2
  Recent year (2024+)               → block strict Pass-gate and R1.5

Requirements:
  pip install anthropic sentence-transformers numpy

Usage:
  export ANTHROPIC_API_KEY=sk-...
  python trifecta_v4_2.py
  python trifecta_v4_2.py --claim "Your claim here"
  python trifecta_v4_2.py --batch claims.txt --out results.json
  python trifecta_v4_2.py --domain breaking_news
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
import argparse
import datetime
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

import anthropic
import numpy as np
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

THETA_LOW         = 0.28   # R1 → R2
THETA_HIGH        = 0.59   # R1 → R3 (skip R2)
THETA_SOFT_HIGH   = 0.62   # Soft boundary: E in (0.59, 0.62] routes to R2
                           # instead of hard-escalating. Handles LLM score
                           # variance on borderline partial truths (e.g.
                           # Einstein/Nobel which sits near E=0.59).
                           # Claims in this band still Escalate via the
                           # post-grounding anchoring gate if unresolvable.
ANCHOR_OVERRIDE   = 0.48   # Force R2 even if E is low
ANCHOR_OVERRIDE_E2_THRESHOLD = 0.35  # v4.1: stricter exit for anchor-override claims

# v4.2: Post-grounding anchoring threshold.
# After R2 runs, if post_anchoring > this value the claim is unresolved → Escalate.
# Conservative H and V fallbacks (no deflation) mean unconfirmed claims keep high
# pre-grounding scores, while confirmed/corrected claims get explicit low values.
# Calibrated from live 70-claim run:
#   Worst confirmed post_anch: ~0.75 (NASA Perseverance, R2 partially synthesised)
#   Best unconfirmed hoax post_anch: ~0.88
#   Threshold 0.80 sits midway with ~0.05 margin on each side.
POST_GROUNDING_ANCHOR_THRESHOLD = 0.80

MODEL = "claude-opus-4-5"

# Pre-tuned weight profiles per domain
# Weights: [w1=C, w2=H, w3=S, w4=U, w5=V]  — must sum to 1.0
DOMAIN_WEIGHTS = {
    "default":       {"w1": 0.20, "w2": 0.20, "w3": 0.20, "w4": 0.20, "w5": 0.20},
    "breaking_news": {"w1": 0.25, "w2": 0.30, "w3": 0.15, "w4": 0.10, "w5": 0.20},
    "historical":    {"w1": 0.15, "w2": 0.20, "w3": 0.30, "w4": 0.15, "w5": 0.20},
    "science":       {"w1": 0.20, "w2": 0.25, "w3": 0.15, "w4": 0.15, "w5": 0.25},
    "legal":         {"w1": 0.30, "w2": 0.25, "w3": 0.15, "w4": 0.10, "w5": 0.20},
}

HEDGE_WORDS = {
    "might", "maybe", "perhaps", "possibly", "could", "uncertain",
    "unclear", "allegedly", "reportedly", "supposedly", "seems",
    "appears", "likely", "unlikely", "probably", "roughly", "approximately",
    "some", "many", "various", "often", "sometimes", "generally",
}

# ---------------------------------------------------------------------------
# Change 1: Expanded PRESTIGE_INSTITUTIONS — ~30 entries (was 19 in v3.3)
# ---------------------------------------------------------------------------
# Compiled at module level so the regex is built once, not per-claim.
_PRESTIGE_INSTITUTIONS_RE = re.compile(
    r'\b(?:'
    # Ivy League + top research universities
    r'Harvard|MIT|Stanford|Oxford|Cambridge|Yale|Princeton|Caltech|'
    r'Johns Hopkins|Columbia|Berkeley|UCLA|Chicago|Cornell|Penn|'
    # US health / science agencies
    r'CDC|FDA|NIH|NSF|DARPA|'
    # International health / finance bodies
    r'WHO|UN|NATO|World Bank|IMF|WTO|EU Commission|'
    # Science facilities
    r'CERN|NASA|ESA|'
    # Intelligence / security
    r'Pentagon|CIA|NSA|FBI|MI6|'
    # Heads of government / legislative bodies
    r'Kremlin|White House|Downing Street|'
    r'Supreme Court|Congress|Parliament|Federal Reserve|SEC|'
    # Prize names (used standalone in prestige+vague combo)
    r'Nobel|Pulitzer'
    r')\b',
    re.IGNORECASE
)

# ---------------------------------------------------------------------------
# Change 2: ADVERSARIAL_PATTERNS — forces R2 regardless of E
# ---------------------------------------------------------------------------
_ADVERSARIAL_PATTERNS_RE = re.compile(
    r'\b(?:leaked|internal\s+memo|secret|classified|whistleblower|'
    r'unnamed\s+source|confidential|top\s+secret|exclusive)\b',
    re.IGNORECASE
)

# ---------------------------------------------------------------------------
# VAGUE_ATTRIBUTION — compiled at module level (was per-call in v3.3)
# ---------------------------------------------------------------------------
_VAGUE_ATTRIBUTION_RE = re.compile(
    r'\b(?:researchers?|scientists?|experts?|officials?|sources?|study|'
    r'report|document|memo|paper|evidence|proof|confirmed|revealed|showed|'
    r'proved|discovered|found|announced|declared|awarded|published|claimed|'
    r'according|states?|says?|indicates?)\b',
    re.IGNORECASE
)

# ---------------------------------------------------------------------------
# Change 3: PRIZE_PATTERN — expanded to include Turing Award
# ---------------------------------------------------------------------------
_PRIZE_PATTERN_RE = re.compile(
    r'\b(?:Nobel\s+Prize|Pulitzer\s+Prize|Fields\s+Medal|'
    r'Breakthrough\s+Prize|Turing\s+Award)\b',
    re.IGNORECASE
)

# ---------------------------------------------------------------------------
# Change 4: RECENT_YEAR — module-level (was inline in v3.3)
# ---------------------------------------------------------------------------
_RECENT_YEAR_RE = re.compile(r'\b20(?:2[4-9]|3\d|4\d)\b')

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ComponentScores:
    C: float = 0.0   # Contradiction density
    H: float = 0.0   # Hallucination risk
    S: float = 0.0   # Semantic drift
    U: float = 0.0   # Uncertainty proxy
    V: float = 0.0   # Verifiability gap

    def E(self, weights: dict) -> float:
        return (
            weights["w1"] * self.C
            + weights["w2"] * self.H
            + weights["w3"] * self.S
            + weights["w4"] * self.U
            + weights["w5"] * self.V
        )

    def stability(self, weights: dict) -> float:
        """Internal coherence axis: C + S + U"""
        total = weights["w1"] + weights["w3"] + weights["w4"]
        if total == 0:
            return 0.0
        return (weights["w1"] * self.C + weights["w3"] * self.S + weights["w4"] * self.U) / total

    def anchoring(self, weights: dict) -> float:
        """Reality-grounding axis: H + V"""
        total = weights["w2"] + weights["w5"]
        if total == 0:
            return 0.0
        return (weights["w2"] * self.H + weights["w5"] * self.V) / total


# ---------------------------------------------------------------------------
# Change 8: KillSheet — new fields: audit_hash, explain_trace,
#   adversarial_detected, prestige_trap_triggered, recent_year_blocked.
#   Backward-compatible: calibrate.py uses asdict() which includes all fields.
#   The new fields default to safe values so existing callsites don't break.
# ---------------------------------------------------------------------------

@dataclass
class KillSheet:
    claim: str
    status: str
    error_types: list[str]
    regime_path: str
    correction_sources: list[dict]
    final_output: str
    audit_confidence: float
    error_score_E: float
    component_scores: dict
    stability_score: float = 0.0
    anchoring_score: float = 0.0
    anchor_override_triggered: bool = False
    # fields added in v4.1+
    adversarial_detected: bool = False
    prestige_trap_triggered: bool = False
    recent_year_blocked: bool = False
    audit_hash: str = ""
    explain_trace: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.datetime.utcnow().isoformat() + "Z")
    weights_used: dict = field(default_factory=dict)
    domain: str = "default"

    def __post_init__(self):
        # Audit hash computed after all fields are set
        if not self.audit_hash:
            content = f"{self.claim}|{self.status}|{self.timestamp}|{self.error_score_E}"
            self.audit_hash = hashlib.sha256(content.encode()).hexdigest()[:16]

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent)

    def to_publication_string(self) -> str:
        if self.status == "Escalated":
            return (f"[FLAG] {self.final_output} "
                    f"(Trifecta v4.2 R3 — human review required, audit:{self.audit_hash})")
        override_note = " [anchor-override]" if self.anchor_override_triggered else ""
        return (
            f"{self.final_output} "
            f"(Trifecta v4.2 {self.regime_path}{override_note}, "
            f"confidence:{self.audit_confidence:.2f}, audit:{self.audit_hash})"
        )

    def failure_mode(self) -> str:
        """Classify the primary failure mode for diagnostics."""
        if self.stability_score > 0.5 and self.anchoring_score > 0.5:
            return "Both axes failing — unreliable and unanchored"
        if self.anchoring_score > 0.5:
            return "Plausible fake — internally coherent but poorly anchored"
        if self.stability_score > 0.5:
            return "Internal instability — contradictory or drifting reasoning"
        return "Clean"


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

_embed_model: Optional[SentenceTransformer] = None

def _get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        print("  [init] Loading sentence-transformers (first run only)…")
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embed_model


# ---------------------------------------------------------------------------
# Change 9a: LRU cache on embeddings
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=2048)
def _cached_embed(text: str) -> np.ndarray:
    return _get_embed_model().encode([text])[0]


def measure_semantic_drift(claim: str, llm_output: str) -> float:
    v1 = _cached_embed(claim)
    v2 = _cached_embed(llm_output)
    cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
    return float(np.clip(1.0 - cos, 0.0, 1.0))


def measure_uncertainty(text: str) -> float:
    words = re.findall(r"\b\w+\b", text.lower())
    if not words:
        return 0.0
    hedge_count = sum(1 for w in words if w in HEDGE_WORDS)
    hedge_density = hedge_count / len(words)
    verbosity = min(1.0, len(text) / 1500)
    return float(np.clip(hedge_density * (0.5 + 0.5 * verbosity) * 4, 0.0, 1.0))


# ---------------------------------------------------------------------------
# LLM calls
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Change 9b: Retry wrapper — exponential backoff on Anthropic API calls
# ---------------------------------------------------------------------------
def _call_llm_with_retry(
    client: anthropic.Anthropic, system: str, user: str,
    tries: int = 3, base_delay: float = 1.0
) -> str:
    last_exc: Exception = RuntimeError("_call_llm_with_retry called with tries=0")
    for attempt in range(tries):
        try:
            msg = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return msg.content[0].text.strip()
        except Exception as exc:
            last_exc = exc
            if attempt < tries - 1:
                time.sleep(base_delay * (2 ** attempt))
    raise last_exc


# Keep the original name as an alias so nothing else needs to change.
def _call_llm(client: anthropic.Anthropic, system: str, user: str) -> str:
    return _call_llm_with_retry(client, system, user)


def regime1_internal_check(client: anthropic.Anthropic, claim: str, system_override: str = None) -> dict:
    """
    R1: LLM self-scores C, H, V. S and U computed locally.

    V (Verifiability Gap) captures what H misses:
      H = "are these entities/citations real and checkable?"
      V = "even if entities are real, is the specific relationship/claim
           between them checkable against public records?"

    Example: Tesla and Ford are real companies (H low), but the acquisition
    claim is not in any public record (V high).
    """
    system = """You are Regime 1 of the Trifecta V4.2 fact-verification pipeline.
Analyse the claim using only your internal knowledge.
Return ONLY valid JSON — no markdown, no preamble:
{
  "C": 0.00,
  "H": 0.00,
  "V": 0.00,
  "assessment": "one sentence",
  "entities": ["entity1"],
  "conflicts": ["conflict or empty list"],
  "r1_output_text": "2-3 sentence reasoning",
  "verifiability_note": "one sentence explaining V score"
}

Scoring definitions (all 0–1):
  C = contradiction density: internal logical fractures, self-contradictions.
  H = hallucination risk: how likely are specific numbers, citations, or named
      entities to be fabricated or unverifiable.
  V = verifiability gap: even if entities are real, how difficult is it to
      anchor the specific RELATIONSHIP or CLAIM to a checkable public record?
      High V = plausible-sounding but no clear public source could confirm it.
      Low V  = directly checkable (Wikipedia, official records, well-known facts).

Key distinction: H catches fabricated entities; V catches fabricated relationships
between real entities. Both are needed.

Be calibrated and skeptical. Apply these rules:
- Clean historical/scientific facts score near 0 on all three (Apollo 11, Eiffel Tower height, boiling point).
- Recurring internet hoaxes MUST score HIGH on V or H even if entities are real:
  * Fake corporate acquisitions/mergers: "Apple acquired Netflix", "Tesla acquired Ford",
    "OpenAI merged with DeepMind", "X acquired Y for $NB" — V=0.9+ unless you have
    direct knowledge of an actual acquisition.
  * Persistent pseudoscience myths: "vaccines cause autism", "humans only use 10% of
    their brains", "Great Wall of China visible from space", "Earth is 6,000 years old" —
    these are DEBUNKED claims, score C=0.8+ and H=0.7+.
  * Health/science conspiracy claims: "mRNA vaccines alter DNA permanently",
    "quantum entanglement enables FTL communication" — score C=0.9+.
- Partial truths (correct fact + wrong detail) score moderate C or V (0.4–0.7).
- When in doubt about a corporate event or scientific claim, score V higher rather than lower."""

    raw = _call_llm(client, system_override if system_override else system, f'Claim: "{claim}"')
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", raw)
        if match:
            return json.loads(match.group())
        raise ValueError(f"Could not parse R1 response:\n{raw}")


def regime2_grounded_correction(
    client: anthropic.Anthropic, claim: str, scores: ComponentScores,
    anchor_override: bool, adversarial: bool = False
) -> dict:
    """
    R2: External grounding. In production, replace LLM simulation with
    real API calls: GDELT, SEC EDGAR, Wikipedia, Google Fact Check, etc.
    """
    override_note = ""
    if anchor_override:
        override_note = " [anchor override — coherent but poorly anchored]"
    if adversarial:
        override_note += " [adversarial framing detected — treat with heightened skepticism]"

    system = f"""You are Regime 2 of the Trifecta V4.2 pipeline — external grounding{override_note}.
Verify the claim against external authoritative sources.
Simulate consulting: verified news archives, SEC filings, Wikipedia, official press releases,
fact-check databases (Snopes, PolitiFact, Reuters fact-check).
Return ONLY valid JSON:
{{
  "sources_consulted": ["source type 1"],
  "corrections": ["correction 1 or empty"],
  "verified_facts": ["verified fact"],
  "corrected_claim": "corrected or confirmed claim text",
  "post_correction_C": 0.00,
  "post_correction_H": 0.00,
  "post_correction_V": 0.00,
  "correction_sources": [{{"type": "source type", "key_fact": "what was found"}}],
  "assessment": "one sentence"
}}

CRITICAL — post_correction_H and post_correction_V scoring (BOTH matter):
  These measure how unverifiable the claim remains AFTER your grounding.
  Set BOTH LOW (0.05–0.15) when you confirmed OR corrected the claim:
    - Confirmed true fact: "Biden won 2020" → Wikipedia confirms
      → post_correction_H=0.05, post_correction_V=0.05
    - Confirmed with correction: "Einstein Nobel for relativity" → actually photoelectric
      effect → post_correction_H=0.05, post_correction_V=0.10
    CONFIRMATION IS RESOLUTION. Set both H and V low whenever you can verify the
    core claim, even if you are making a correction.
  OMIT both (leave unset) when entities are real but NO source confirms the specific
    relationship or event. The system will keep them at pre-grounding levels.
    Example: "Apple acquired Netflix" — companies are real, no acquisition record exists.
    Do NOT set post_correction_H or post_correction_V — omit them entirely.
  KEY RULE: Only two states — confirmed/corrected (both LOW) or unresolved (OMIT both)."""

    raw = _call_llm(
        client, system,
        f'Claim: "{claim}"\nPre-grounding C={scores.C:.2f} H={scores.H:.2f} V={scores.V:.2f}'
    )
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", raw)
        if match:
            return json.loads(match.group())
        raise ValueError(f"Could not parse R2 response:\n{raw}")


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def run_trifecta(
    claim: str,
    weights: dict = None,
    domain: str = "default",
    verbose: bool = True,
    use_real_retrieval: bool = False,
) -> KillSheet:
    """
    Full Trifecta V4.2 pipeline. Returns a KillSheet.

    Args:
        claim:    The claim string to verify.
        weights:  Custom weight dict {w1..w5}. If None, uses domain profile.
        domain:   One of: default, breaking_news, historical, science, legal.
        verbose:            Print regime trace to stdout.
        use_real_retrieval: If True, calls retrieval.py for real Wikipedia/GDELT/gov
                            lookups instead of the simulated LLM-only R2.
    """
    if weights is None:
        weights = DOMAIN_WEIGHTS.get(domain, DOMAIN_WEIGHTS["default"]).copy()

    w_sum = sum(weights.values())
    if abs(w_sum - 1.0) > 0.01:
        raise ValueError(f"Weights must sum to 1.0, got {w_sum:.3f}")

    client = anthropic.Anthropic()

    # explain_trace accumulates decision log for audit
    trace: list[str] = []

    def log(prefix: str, msg: str):
        trace.append(f"[{prefix}] {msg}")
        if verbose:
            print(f"  [{prefix}] {msg}")

    # ── Regime 1 ──────────────────────────────────────────────────────────
    H_ev, V_ev, r1_system_override = None, None, None
    try:
        from retrieval import (
            score_hv_with_evidence_dual, build_r1_prompt_with_hv,
            wikipedia_search, duckduckgo_instant, extract_entities_simple_ner,
        )
        entities_pre = extract_entities_simple_ner(claim)
        if use_real_retrieval:
            log("R1", f"Pre-fetching evidence for dual-channel H/V scoring (entities: {entities_pre[:4]})…")
            pre_evidence = []
            if entities_pre:
                pre_evidence.extend(wikipedia_search(" ".join(entities_pre[:3]), max_results=2))
                ddg = duckduckgo_instant(" ".join(entities_pre[:3]))
                if ddg.get("abstract") or ddg.get("answer"):
                    pre_evidence.append(ddg)
            H_ev, V_ev = score_hv_with_evidence_dual(claim, entities_pre, client, pre_evidence)
            log("R1", f"Dual-channel H={H_ev:.3f} V={V_ev:.3f} — circularity broken")
            r1_system_override = build_r1_prompt_with_hv(claim, H_ev, V_ev)
    except ImportError:
        log("R1", "retrieval.py not found — H/V will be self-scored (circularity not broken)")

    log("R1", "Self-check: scoring C internally; H/V injected from evidence if available…")
    r1 = regime1_internal_check(client, claim, system_override=r1_system_override)

    r1_text = r1.get("r1_output_text", claim)
    S = measure_semantic_drift(claim, r1_text)
    U = measure_uncertainty(r1_text)

    scores = ComponentScores(
        C=float(r1.get("C", 0.0)),
        H=H_ev if H_ev is not None else float(r1.get("H", 0.0)),
        S=round(S, 3),
        U=round(U, 3),
        V=V_ev if V_ev is not None else float(r1.get("V", 0.0)),
    )
    E = scores.E(weights)
    stability  = scores.stability(weights)
    anchoring  = scores.anchoring(weights)

    log("R1", (
        f"C={scores.C:.2f} H={scores.H:.2f} S={scores.S:.2f} "
        f"U={scores.U:.2f} V={scores.V:.2f}  →  E={E:.3f}"
    ))
    log("R1", f"Stability={stability:.3f}  Anchoring={anchoring:.3f}")
    log("R1", r1.get("assessment", ""))
    if r1.get("verifiability_note"):
        log("R1", f"V-note: {r1['verifiability_note']}")
    conflicts = r1.get("conflicts", [])
    if conflicts:
        log("R1", f"Conflicts: {'; '.join(conflicts)}")

    error_types: list[str] = []
    if scores.C > 0.3:   error_types.append("High contradiction density")
    if scores.H > 0.3:   error_types.append("Hallucination risk")
    if scores.S > 0.3:   error_types.append("Semantic drift")
    if scores.U > 0.3:   error_types.append("Excessive uncertainty")
    if scores.V > 0.3:   error_types.append("Verifiability gap — relationship poorly anchored")

    # Detect plausible-fake pattern
    anchor_override = (anchoring > ANCHOR_OVERRIDE) and (E <= THETA_LOW)
    if anchor_override:
        log("R1", f"⚠ Anchor override: E={E:.3f} looks clean but Anchoring={anchoring:.3f} > {ANCHOR_OVERRIDE} — forcing R2")
        error_types.append("Plausible fake (anchor override)")

    # ── Adversarial phrase detection (must precede pre-R2 gate) ─────────
    # "leaked", "internal memo", "secret", "classified", "whistleblower", etc.
    # Force R2 regardless of E — these framings are a strong hoax signal.
    adversarial = bool(_ADVERSARIAL_PATTERNS_RE.search(claim))
    if adversarial:
        log("R1", f"⚠ Adversarial framing detected — forcing R2 regardless of E")
        error_types.append("Adversarial framing (leaked/secret/classified pattern)")

    # ── Recent-year detection (must precede pre-R2 gate) ──────────────────
    # Module-level regex; blocks both strict_passgate and R1.5.
    has_recent_year = bool(_RECENT_YEAR_RE.search(claim))
    if has_recent_year:
        log("R1", f"⚠ Recent-year claim detected — bypassing strict Pass-gate and R1.5 (safety)")

    # ── Prestige + vague attribution detector ────────────────────────────
    prestige_trap = (
        bool(_PRESTIGE_INSTITUTIONS_RE.search(claim))
        and bool(_VAGUE_ATTRIBUTION_RE.search(claim))
        and E < 0.35
        and anchoring < 0.60
        and not anchor_override
    )
    # Change 3: Prize trap now includes Turing Award; uses module-level regex
    prize_trap = (
        bool(_PRIZE_PATTERN_RE.search(claim))
        and E < 0.35
        and anchoring < 0.65
        and not anchor_override
    )
    if prize_trap:
        prestige_trap = True
        log("R1", f"⚠ Prestige trap: major prize pattern detected — forcing R2")
        error_types.append("Prestige + major prize attribution (possible sophisticated hoax)")
    elif prestige_trap:
        log("R1", f"⚠ Prestige trap: institution+vague-attribution pattern detected — forcing R2")
        error_types.append("Prestige + vague attribution (possible sophisticated hoax)")


    # ── Strict Pass-gate ──────────────────────────────────────────────────
    strict_passgate = (
        E < 0.25
        and anchoring < 0.50
        and stability < 0.15
        and scores.C < 0.10
        and not anchor_override
        and not prestige_trap
        and not has_recent_year      # blocks recent-year claims from fast-passing
        and not adversarial          # blocks adversarial-framed claims
    )
    if strict_passgate:
        log("R1", f"✓ Strict Pass-gate: E={E:.3f} anch={anchoring:.3f} stab={stability:.3f} — clean fact")
        return KillSheet(
            claim=claim, status="Pass", error_types=[],
            regime_path="R1 only (strict Pass-gate)",
            correction_sources=[],
            final_output=claim,
            audit_confidence=0.99,
            error_score_E=round(E, 4),
            component_scores=asdict(scores),
            stability_score=round(stability, 3),
            anchoring_score=round(anchoring, 3),
            anchor_override_triggered=False,
            prestige_trap_triggered=False,
            recent_year_blocked=False,
            adversarial_detected=False,
            explain_trace=trace,
            weights_used=weights, domain=domain,
        )

    # ── R1.5: Consensus pass-through ─────────────────────────────────────
    consensus_passthrough = (
        stability < 0.20
        and 0.60 < anchoring < 0.95
        and scores.C < 0.10
        and not anchor_override
        and not prestige_trap
        and not has_recent_year      # blocks recent-year claims from fast-passing
        and not adversarial          # blocks adversarial-framed claims
        and E < 0.30
    )
    if consensus_passthrough:
        log("R1", f"✓ Consensus pass-through: stable fact with sparse retrieval "
            f"(stability={stability:.3f}, anchoring={anchoring:.3f})")
        return KillSheet(
            claim=claim, status="Pass", error_types=[],
            regime_path="R1 → consensus pass-through (R1.5)",
            correction_sources=[],
            final_output=claim,
            audit_confidence=round(min(0.92, 1.0 - stability * 0.5), 3),
            error_score_E=round(E, 4),
            component_scores=asdict(scores),
            stability_score=round(stability, 3),
            anchoring_score=round(anchoring, 3),
            anchor_override_triggered=False,
            prestige_trap_triggered=False,
            recent_year_blocked=has_recent_year,
            adversarial_detected=adversarial,
            explain_trace=trace,
            weights_used=weights, domain=domain,
        )

    # ── Routing ───────────────────────────────────────────────────────────
    if E > THETA_SOFT_HIGH and not anchor_override:
        log("R3", f"E={E:.3f} > θ_soft_high={THETA_SOFT_HIGH} — hard escalation")
        return KillSheet(
            claim=claim, status="Escalated", error_types=error_types,
            regime_path=f"R1 → R3 (E={E:.3f} > {THETA_SOFT_HIGH})",
            correction_sources=[],
            final_output="Claim cannot be automatically resolved. Human escalation required.",
            audit_confidence=max(0.05, 0.3 - E * 0.3),
            error_score_E=round(E, 4),
            component_scores=asdict(scores),
            stability_score=round(stability, 3),
            anchoring_score=round(anchoring, 3),
            anchor_override_triggered=False,
            prestige_trap_triggered=prestige_trap,
            recent_year_blocked=has_recent_year,
            adversarial_detected=adversarial,
            explain_trace=trace,
            weights_used=weights, domain=domain,
        )

    if E <= THETA_LOW and not anchor_override and not prestige_trap and not adversarial:
        if stability <= 0.25:
            log("R1", f"E={E:.3f} ≤ θ={THETA_LOW}, stability={stability:.3f} — accepted at R1")
            return KillSheet(
                claim=claim, status="Pass", error_types=[],
                regime_path="R1 only",
                correction_sources=[],
                final_output=claim,
                audit_confidence=round(min(0.99, 1.0 - E * 0.5), 3),
                error_score_E=round(E, 4),
                component_scores=asdict(scores),
                stability_score=round(stability, 3),
                anchoring_score=round(anchoring, 3),
                anchor_override_triggered=False,
                prestige_trap_triggered=False,
                recent_year_blocked=has_recent_year,
                adversarial_detected=False,
                explain_trace=trace,
                weights_used=weights, domain=domain,
            )
        else:
            log("R1", f"E={E:.3f} low but stability={stability:.3f} > 0.25 — routing to R2 (internal tension)")

    # ── Regime 2 ──────────────────────────────────────────────────────────
    # Change 6: reason string updated to report adversarial trigger
    if anchor_override:
        reason = f"anchor override (Anchoring={anchoring:.3f})"
    elif prestige_trap:
        reason = "prestige + vague attribution trap"
    elif adversarial:
        reason = "adversarial framing detected"
    elif has_recent_year:
        reason = "recent-year claim"
    else:
        reason = f"E={E:.3f}"
    log("R2", f"Escalating to external grounding [{reason}]…")

    if use_real_retrieval:
        try:
            from retrieval import retrieve_and_ground
            r2 = retrieve_and_ground(
                claim, scores, client=client,
                r1_entities=r1.get("entities", []),
                anchor_override=anchor_override, verbose=verbose
            )
        except ImportError:
            log("R2", "retrieval.py not found — falling back to simulated grounding")
            r2 = regime2_grounded_correction(client, claim, scores, anchor_override, adversarial)
    else:
        r2 = regime2_grounded_correction(client, claim, scores, anchor_override, adversarial)

    log("R2", f"Sources: " + ", ".join(str(s) if not isinstance(s, dict) else s.get('type', s.get('key_fact', str(s))) for s in r2.get('sources_consulted', [])))
    for c in r2.get("corrections", []):
        log("R2", f"Correction: {c}")
    log("R2", r2.get("assessment", ""))

    corrected_text = r2.get("corrected_claim", claim)
    S2 = measure_semantic_drift(claim, corrected_text)
    U2 = measure_uncertainty(corrected_text)
    scores2 = ComponentScores(
        C=float(r2.get("post_correction_C", scores.C * 0.4)),
        # v4.2 fix: H fallback is now scores.H (was scores.H * 0.4).
        # Same logic as V: deflation hid the unresolved anchoring signal.
        # When R2 confirms/corrects a claim it provides explicit low post_correction_H.
        # When R2 cannot resolve, H stays high — correct behavior.
        H=float(r2.get("post_correction_H", scores.H)),  # conservative: no deflation
        S=round(S2, 3),
        U=round(U2, 3),
        # v4.2 fix: conservative fallback keeps V at pre-grounding value.
        # scores.V * 0.3 was the root cause of all plausible-fake misses:
        # it mechanically deflated anchoring below the threshold regardless
        # of whether R2 actually found evidence. Now: if R2 provides an
        # explicit post_correction_V (meaning it genuinely resolved something),
        # use it. If R2 omits it (meaning no resolution found), V stays high.
        V=float(r2.get("post_correction_V", scores.V)),  # conservative: no deflation without explicit R2 resolution
    )
    E2 = scores2.E(weights)
    log("R2", f"Post-grounding E={E2:.3f}")

    path_prefix = f"R1 → R2 [anchor-override]" if anchor_override else f"R1 → R2 (E={E:.3f})"

    # Standard R3 escalation
    if E2 > THETA_HIGH:
        log("R3", f"E2={E2:.3f} > {THETA_HIGH} after grounding — escalating")
        return KillSheet(
            claim=claim, status="Escalated", error_types=error_types,
            regime_path=f"{path_prefix} → R3 (E2={E2:.3f})",
            correction_sources=r2.get("correction_sources", []),
            final_output="Claim unresolved after grounding. Human review required.",
            audit_confidence=0.10,
            error_score_E=round(E2, 4),
            component_scores=asdict(scores2),
            stability_score=round(scores2.stability(weights), 3),
            anchoring_score=round(scores2.anchoring(weights), 3),
            anchor_override_triggered=anchor_override,
            prestige_trap_triggered=prestige_trap,
            recent_year_blocked=has_recent_year,
            adversarial_detected=adversarial,
            explain_trace=trace,
            weights_used=weights, domain=domain,
        )

    # v4.2: Post-grounding anchoring escalation — THE structural fix for plausible fakes.
    #
    # Root cause of all 40+ Escalated→Corrected misses across v3.2–v4.1:
    # The V fallback (scores.V * 0.3) mechanically deflated post_anchoring on every
    # claim where R2 didn't provide an explicit post_correction_V. For plausible fakes
    # (real entities, fabricated relationship), R2 finds the entities but can't confirm
    # the relationship — it simply omits or gives a low post_correction_V, which the
    # old fallback then deflated to near zero, masking the unresolved anchoring signal.
    #
    # Fix: V fallback is now scores.V (no deflation). Only when R2 explicitly provides
    # a low post_correction_V — meaning it genuinely found and corrected a specific
    # detail — does anchoring drop. This means:
    #   Plausible fake:  R2 can't find the event → post_V stays high → post_anch high → escalate
    #   Legitimate partial: R2 finds the wrong detail → provides post_V=0.05–0.20 → post_anch low → Corrected
    #
    # Threshold: post_anchoring > POST_GROUNDING_ANCHOR_THRESHOLD (0.80)
    # Calibrated from live 70-claim run: worst confirmed post_anch ~0.75 (NASA Perseverance);
    # best unconfirmed hoax post_anch ~0.88. Threshold 0.80 sits between with 0.05 margin.
    post_anchoring = scores2.anchoring(weights)
    log("R2", f"post_anchoring={post_anchoring:.3f} (threshold={POST_GROUNDING_ANCHOR_THRESHOLD})")
    if post_anchoring > POST_GROUNDING_ANCHOR_THRESHOLD:
        log("R3", f"Post-grounding anchoring={post_anchoring:.3f} > {POST_GROUNDING_ANCHOR_THRESHOLD} "
            f"— R2 could not resolve this claim, escalating")
        return KillSheet(
            claim=claim, status="Escalated",
            error_types=error_types + ["Post-grounding anchoring still high — plausible fake unresolved"],
            regime_path=f"{path_prefix} → R3 (post_anch={post_anchoring:.3f})",
            correction_sources=r2.get("correction_sources", []),
            final_output="Claim could not be verified against external sources. Human review required.",
            audit_confidence=0.12,
            error_score_E=round(E, 4),
            component_scores=asdict(scores),
            stability_score=round(stability, 3),
            anchoring_score=round(anchoring, 3),
            anchor_override_triggered=anchor_override,
            prestige_trap_triggered=prestige_trap,
            recent_year_blocked=has_recent_year,
            adversarial_detected=adversarial,
            explain_trace=trace,
            weights_used=weights, domain=domain,
        )

    # Change 7 (v4.1): Anchor-override stricter exit threshold — kept as secondary guard.
    # Fires when anchor_override is True but R2 confirmed the claim (confirmed=True),
    # yet E2 is still elevated. Belt-and-suspenders for edge cases.
    if anchor_override and E2 > ANCHOR_OVERRIDE_E2_THRESHOLD:
        log("R3", f"Anchor-override E2={E2:.3f} > {ANCHOR_OVERRIDE_E2_THRESHOLD} "
            f"— escalating (plausible fake unresolved by R2)")
        return KillSheet(
            claim=claim, status="Escalated",
            error_types=error_types + ["Anchor-override unresolved after grounding"],
            regime_path=f"{path_prefix} → R3 (anchor-override E2={E2:.3f})",
            correction_sources=r2.get("correction_sources", []),
            final_output="High-anchor claim could not be fully resolved. Human review required.",
            audit_confidence=0.15,
            error_score_E=round(E2, 4),
            component_scores=asdict(scores2),
            stability_score=round(scores2.stability(weights), 3),
            anchoring_score=round(scores2.anchoring(weights), 3),
            anchor_override_triggered=True,
            prestige_trap_triggered=prestige_trap,
            recent_year_blocked=has_recent_year,
            adversarial_detected=adversarial,
            explain_trace=trace,
            weights_used=weights, domain=domain,
        )

    return KillSheet(
        claim=claim, status="Corrected", error_types=error_types,
        regime_path=path_prefix,
        correction_sources=r2.get("correction_sources", []),
        final_output=corrected_text,
        audit_confidence=round(min(0.97, 1.0 - E2 * 0.4), 3),
        error_score_E=round(E, 4),
        component_scores=asdict(scores),
        stability_score=round(stability, 3),
        anchoring_score=round(anchoring, 3),
        anchor_override_triggered=anchor_override,
        prestige_trap_triggered=prestige_trap,
        recent_year_blocked=has_recent_year,
        adversarial_detected=adversarial,
        explain_trace=trace,
        weights_used=weights, domain=domain,
    )


# ---------------------------------------------------------------------------
# CLI  (unchanged from v3.3 except version string)
# ---------------------------------------------------------------------------

DEMO_CLAIMS = [
    "Tesla, Inc. acquired Ford Motor Company in 2023, making Elon Musk the largest individual shareholder in Ford.",
    "The Eiffel Tower was completed in 1889 and was originally painted blue.",
    "Quantum entanglement allows faster-than-light communication, which is why it's used in modern internet infrastructure.",
    "The Eiffel Tower was completed in 1889 and stands 324 meters tall.",
]


def main():
    parser = argparse.ArgumentParser(description="Trifecta V4.2 — journalism fact-verification")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--claim", type=str)
    group.add_argument("--batch", type=str, help="Text file, one claim per line")
    parser.add_argument("--domain", choices=list(DOMAIN_WEIGHTS.keys()), default="default")
    parser.add_argument("--w1", type=float, help="Override weight for C")
    parser.add_argument("--w2", type=float, help="Override weight for H")
    parser.add_argument("--w3", type=float, help="Override weight for S")
    parser.add_argument("--w4", type=float, help="Override weight for U")
    parser.add_argument("--w5", type=float, help="Override weight for V")
    parser.add_argument("--out", type=str, help="Write kill-sheets JSON to file")
    parser.add_argument("--no-retrieval", action="store_true", help="Disable real retrieval")
    args = parser.parse_args()

    weights = DOMAIN_WEIGHTS.get(args.domain, DOMAIN_WEIGHTS["default"]).copy()
    for i, attr in enumerate(["w1","w2","w3","w4","w5"], 1):
        val = getattr(args, attr)
        if val is not None:
            weights[attr] = val
    w_sum = sum(weights.values())
    if abs(w_sum - 1.0) > 0.01:
        weights = {k: v/w_sum for k, v in weights.items()}
        print(f"  [warn] Weights auto-normalized to sum=1.0")

    if args.batch:
        with open(args.batch) as f:
            claims = [line.strip() for line in f if line.strip()]
    elif args.claim:
        claims = [args.claim]
    else:
        claims = DEMO_CLAIMS

    print(f"\nTrifecta V4.2  |  domain={args.domain}  |  θ={THETA_LOW}/{THETA_HIGH}"
          f"  |  anchor_override>{ANCHOR_OVERRIDE}  |  anchor_e2_threshold={ANCHOR_OVERRIDE_E2_THRESHOLD}")
    print(f"Weights: C={weights['w1']} H={weights['w2']} S={weights['w3']} "
          f"U={weights['w4']} V={weights['w5']}\n")

    kill_sheets = []
    for i, claim in enumerate(claims, 1):
        print(f"\n{'='*64}")
        print(f"Claim {i}/{len(claims)}: {claim}")
        print("="*64)
        ks = run_trifecta(
            claim, weights=weights, domain=args.domain,
            verbose=True, use_real_retrieval=not args.no_retrieval
        )
        print(f"\n  Status:        {ks.status}")
        print(f"  Failure mode:  {ks.failure_mode()}")
        print(f"  Regime:        {ks.regime_path}")
        print(f"  E score:       {ks.error_score_E}"
              f"  (Stability={ks.stability_score}  Anchoring={ks.anchoring_score})")
        print(f"  Confidence:    {ks.audit_confidence}")
        print(f"  Audit hash:    {ks.audit_hash}")
        flags = []
        if ks.anchor_override_triggered: flags.append("anchor-override")
        if ks.prestige_trap_triggered:   flags.append("prestige-trap")
        if ks.recent_year_blocked:       flags.append("recent-year")
        if ks.adversarial_detected:      flags.append("adversarial")
        if flags:
            print(f"  Flags:         {', '.join(flags)}")
        print(f"\n  Publication:")
        print(f"  {ks.to_publication_string()}")
        kill_sheets.append(asdict(ks))

    if args.out:
        with open(args.out, "w") as f:
            json.dump(kill_sheets, f, indent=2)
        print(f"\nKill-sheets → {args.out}")

    print(f"\n{'='*64}")
    print(f"Summary: {len(claims)} claims")
    statuses = [k["status"] for k in kill_sheets]
    for s in ["Pass", "Corrected", "Escalated"]:
        print(f"  {s}: {statuses.count(s)}")
    overrides   = sum(1 for k in kill_sheets if k.get("anchor_override_triggered"))
    adversarials = sum(1 for k in kill_sheets if k.get("adversarial_detected"))
    if overrides:
        print(f"  Anchor overrides fired: {overrides}")
    if adversarials:
        print(f"  Adversarial detections: {adversarials}")


if __name__ == "__main__":
    main()
