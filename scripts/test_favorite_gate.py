#!/usr/bin/env python3
"""Unit test for the favorite-gate decision logic (no pytest needed).

Run in the project venv from the repo root:
    python3 scripts/test_favorite_gate.py

Imports the REAL `_favorite_gate_blocks` from the strategy and exercises the
full emit decision (would_signal -> side -> gates) against the 4 favorite/
longshot buckets + the legacy NO-only / both-sides modes. Exits non-zero on any
failure so it can gate a deploy.
"""
import sys
from pathlib import Path

# Allow `python3 scripts/test_favorite_gate.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from src.strategies.v12_model import _favorite_gate_blocks, _no_band_blocks
except Exception as exc:  # pragma: no cover - environment hint
    print(f"FAILED to import gate helpers: {exc}")
    print("Run this from the repo root inside the venv (needs numpy/pandas).")
    sys.exit(2)


def decide(pred_p_no, market_p_no, *, buffer=0.05, conf_thresh=0.15,
           favorite_gate=False, drop_yes=False):
    """Mirror of V12Model._on_kalshi_update's emit decision (side select + gates).

    Uses the REAL `_favorite_gate_blocks`. The would_signal/side lines are copied
    verbatim from the strategy:
        gap = pred_p_no - market_p_no
        conf = abs(pred_p_no - 0.5)
        would_signal = (abs(gap) > buffer) and (conf > conf_thresh)
        side = "no" if gap > 0 else "yes"
    Returns: 'emit:no' | 'emit:yes' | 'no_signal' | 'suppress:favgate' | 'suppress:yescut'
    """
    gap = pred_p_no - market_p_no
    conf = abs(pred_p_no - 0.5)
    would_signal = (abs(gap) > buffer) and (conf > conf_thresh)
    if not would_signal:
        return "no_signal"
    side = "no" if gap > 0 else "yes"
    if _favorite_gate_blocks(favorite_gate, market_p_no):
        return "suppress:favgate"
    if (not favorite_gate) and drop_yes and side == "yes":
        return "suppress:yescut"
    return f"emit:{side}"


def main():
    fails = []

    # --- 1. Direct tests of the pure gate helper (the new code) ---
    gate_cases = [
        # (favorite_gate, market_p_no, expected_blocks)
        (False, 0.40, False),   # gate off -> never blocks
        (False, 0.60, False),
        (True,  0.40, False),   # gate on, market favors YES (NO<50c) -> trade
        (True,  0.60, True),    # gate on, market favors NO (NO>=50c) -> block
        (True,  0.50, True),    # boundary: >= 0.50 blocks
        (True,  0.4999, False), # just inside the trade regime
    ]
    for fg, mpno, exp in gate_cases:
        got = _favorite_gate_blocks(fg, mpno)
        ok = got == exp
        if not ok:
            fails.append(f"_favorite_gate_blocks({fg}, {mpno}) = {got}, expected {exp}")

    # --- 2. Full decision across the 4 buckets + legacy modes ---
    # (name, pred_p_no, market_p_no, favorite_gate, drop_yes, expected)
    cases = [
        # favorite-gate ON = the OOS-validated rule
        ("NO-longshot  (mkt favors YES, model NO)",  0.70, 0.40, True,  False, "emit:no"),
        ("YES-favorite (mkt favors YES, model YES)", 0.30, 0.40, True,  False, "emit:yes"),
        ("NO-favorite  (mkt favors NO, model NO)",   0.75, 0.60, True,  False, "suppress:favgate"),
        ("YES-longshot (mkt favors NO, model YES)",  0.30, 0.60, True,  False, "suppress:favgate"),
        # gate ON must OVERRIDE drop_yes in-regime (YES-favorite still fires)
        ("YES-favorite w/ drop_yes=1 (gate wins)",   0.30, 0.40, True,  True,  "emit:yes"),
        # favorite-gate OFF -> legacy behavior preserved
        ("legacy NO-only: NO fires",                 0.75, 0.60, False, True,  "emit:no"),
        ("legacy NO-only: YES cut",                  0.30, 0.40, False, True,  "suppress:yescut"),
        ("legacy both-sides: YES fires",             0.30, 0.40, False, False, "emit:yes"),
        ("legacy both-sides: NO fires",              0.75, 0.60, False, False, "emit:no"),
        # trigger threshold respected
        ("below buffer -> no signal",                0.52, 0.50, True,  False, "no_signal"),
        ("NO-longshot but low conf -> no signal",    0.55, 0.40, True,  False, "no_signal"),
    ]
    for name, pno, mpno, fg, dy, exp in cases:
        got = decide(pno, mpno, favorite_gate=fg, drop_yes=dy)
        ok = got == exp
        flag = "ok " if ok else "FAIL"
        print(f"  [{flag}] {name:<42} -> {got}")
        if not ok:
            fails.append(f"{name}: got {got}, expected {exp}")

    # --- NO-price band gate (15-40c) ---
    band = [
        ("NO 25c in [15,40] -> trade",  ("no", 0.25, 15, 40), False),
        ("NO 10c below floor -> block", ("no", 0.10, 15, 40), True),
        ("NO 45c above ceil -> block",  ("no", 0.45, 15, 40), True),
        ("NO 15c at floor -> trade",    ("no", 0.15, 15, 40), False),
        ("NO 40c at ceil -> block",     ("no", 0.40, 15, 40), True),
        ("YES never blocked by band",   ("yes", 0.05, 15, 40), False),
        ("no bounds -> never block",    ("no", 0.02, None, None), False),
    ]
    for name, args, exp in band:
        got = _no_band_blocks(*args)
        ok = got == exp
        print(f"  [{'ok ' if ok else 'FAIL'}] {name:<32} -> blocks={got}")
        if not ok:
            fails.append(f"{name}: got {got}, expected {exp}")

    print()
    if fails:
        print(f"{len(fails)} FAILURE(S):")
        for f in fails:
            print("  -", f)
        sys.exit(1)
    print(f"ALL {len(gate_cases) + len(cases)} CHECKS PASSED")
    sys.exit(0)


if __name__ == "__main__":
    main()
