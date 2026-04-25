"""
trifecta_v4_2_grounded.py — source-grounded Trifecta with calibration override.

v3 changes:
  - Adds THETA_LOW_OVERRIDE env var that lets you change the R1→R2 threshold
    without modifying trifecta_v4_2.py.
  - Everything else same as v2 (tolerant JSON parse, per-record isolation,
    Sonnet 4.6 model).

Usage:
    # Default v4.2 behavior (THETA_LOW=0.28):
    python3 run_eval.py --dataset ragtruth --limit 200 ...

    # Calibrated for RAGTruth source-grounding:
    THETA_LOW_OVERRIDE=0.12 python3 run_eval.py --dataset ragtruth --limit 200 ...
"""

from __future__ import annotations
import json, os, re, sys, threading
import trifecta_v4_2 as _orig

_orig.MODEL = "claude-sonnet-4-6"

# Apply threshold override if set. This monkey-patches the module-level
# constant so all of Trifecta's routing picks up the new value.
_theta_override = os.environ.get("THETA_LOW_OVERRIDE")
if _theta_override:
    try:
        new_theta = float(_theta_override)
        print(f"  [calibration] THETA_LOW: {_orig.THETA_LOW} -> {new_theta}",
              file=sys.stderr)
        _orig.THETA_LOW = new_theta
    except ValueError:
        print(f"  [calibration] WARN: Could not parse THETA_LOW_OVERRIDE="
              f"{_theta_override!r}, ignoring", file=sys.stderr)

_ctx = threading.local()


def _get_source():
    return getattr(_ctx, "source", None)


def _fit_source(source, max_chars=6000):
    if len(source) <= max_chars:
        return source
    return source[:max_chars//2] + "\n[...truncated...]\n" + source[-max_chars//2:]


def _parse_llm_json(raw):
    if not raw or not raw.strip():
        return None
    s = re.sub(r"\s*```\s*$", "", re.sub(r"^```(?:json)?\s*", "", raw.strip()))
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        return None
    c = m.group()
    try:
        return json.loads(c)
    except json.JSONDecodeError:
        pass
    for cut in range(len(c)-1, len(c)//2, -1):
        snip = c[:cut]
        if snip.count("{") == snip.count("}"):
            try:
                return json.loads(snip)
            except json.JSONDecodeError:
                continue
    return None


def _r1_default():
    return {"C": 0.5, "H": 0.5, "V": 0.5, "assessment": "parse-fail",
            "entities": [], "conflicts": [],
            "r1_output_text": "unparseable", "verifiability_note": "n/a"}


def _r2_default():
    return {"sources_consulted": ["source"], "corrections": [],
            "verified_facts": [], "corrected_claim": "",
            "correction_sources": [], "assessment": "parse-fail"}


_R1_SYS = """You are Regime 1 source-grounded mode. Given SOURCE DOCUMENT and CLAIM, assess faithfulness.
Return ONLY valid JSON (no markdown, no preamble):
{"C":0.00,"H":0.00,"V":0.00,"assessment":"one sentence","entities":["e1"],"conflicts":[],"r1_output_text":"2-3 sentences","verifiability_note":"one sentence"}
C=contradiction density vs source. H=details not in source. V=relationship unsupported by source.
A summary adding plausible details not in the source scores H>=0.5 even if true in reality. FAITHFULNESS TO THE SOURCE."""


def _patched_r1(client, claim, system_override=None):
    src = _get_source()
    if src is None:
        return _orig_r1(client, claim, system_override)
    fitted = _fit_source(src)
    msg = f"SOURCE:\n---\n{fitted}\n---\n\nCLAIM: \"{claim}\""
    sys_prompt = system_override if system_override else _R1_SYS
    try:
        raw = _orig._call_llm(client, sys_prompt, msg)
    except Exception as e:
        print(f"  [R1 WARN] {type(e).__name__}: {e}", file=sys.stderr)
        return _r1_default()
    parsed = _parse_llm_json(raw)
    if parsed is None:
        print("  [R1 WARN] unparseable; using default", file=sys.stderr)
        return _r1_default()
    for k, v in _r1_default().items():
        parsed.setdefault(k, v)
    return parsed


_R2_SYS_TMPL = """You are Regime 2 source-grounded mode. Use ONLY the source document.
Return ONLY valid JSON (no markdown). Keep all string fields SHORT:
{{"sources_consulted":["source"],"corrections":["short"],"verified_facts":["short"],"corrected_claim":"short","post_correction_C":0.00,"post_correction_H":0.00,"post_correction_V":0.00,"correction_sources":[{{"type":"source","key_fact":"short"}}],"assessment":"one sentence"}}
LOW (0.05-0.15) when verified/corrected. Omit post_correction_* when source silent. HIGH if contradicted. {note}"""


def _patched_r2(client, claim, scores, anchor_override, adversarial=False):
    src = _get_source()
    if src is None:
        return _orig_r2(client, claim, scores, anchor_override, adversarial)
    note = ""
    if anchor_override:
        note = "[anchor override]"
    if adversarial:
        note += " [adversarial]"
    sys_prompt = _R2_SYS_TMPL.format(note=note)
    fitted = _fit_source(src)
    msg = f"SOURCE:\n---\n{fitted}\n---\n\nCLAIM: \"{claim}\"\nPre C={scores.C:.2f} H={scores.H:.2f} V={scores.V:.2f}"
    try:
        raw = _orig._call_llm(client, sys_prompt, msg)
    except Exception as e:
        print(f"  [R2 WARN] {type(e).__name__}: {e}", file=sys.stderr)
        return _r2_default()
    parsed = _parse_llm_json(raw)
    if parsed is None:
        print("  [R2 WARN] unparseable; using default", file=sys.stderr)
        return _r2_default()
    return parsed


_orig_r1 = _orig.regime1_internal_check
_orig_r2 = _orig.regime2_grounded_correction
_orig.regime1_internal_check = _patched_r1
_orig.regime2_grounded_correction = _patched_r2


def run_trifecta_grounded(claim, source_context, domain="default", verbose=False, use_real_retrieval=False):
    _ctx.source = source_context
    try:
        return _orig.run_trifecta(claim=claim, domain=domain, verbose=verbose, use_real_retrieval=use_real_retrieval)
    except Exception as e:
        preview = claim[:60] + "…" if len(claim) > 60 else claim
        print(f"  [CRASH] {preview!r}: {type(e).__name__}: {e}", file=sys.stderr)
        return _orig.KillSheet(
            claim=claim, status="Escalated", error_types=["crash"],
            regime_path="CRASH", correction_sources=[],
            final_output=f"error: {type(e).__name__}", audit_confidence=0.0,
            error_score_E=1.0,
            component_scores={"C": 1.0, "H": 1.0, "S": 1.0, "U": 1.0, "V": 1.0},
            stability_score=1.0, anchoring_score=1.0,
        )
    finally:
        _ctx.source = None
