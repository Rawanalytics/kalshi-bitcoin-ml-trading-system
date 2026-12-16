#!/usr/bin/env python3
"""Reconstruct SESSION-STRATIFIED CALIBRATION from the v12 fold caches.

WHY: the live engine never persists predictions, so we regenerate them by
running the production model over the training fold caches (which store the
feature matrix + label_no_wins + signal_ts). Tests the "US data-quality"
hypothesis: does the model's SKILL (AUC) concentrate in US hours (14-23 UTC)?

UNIT = market, and we take the **EARLIEST** prediction per market (near the
15-min open). This is the real skill test: a genuine forecast with maximum
time-to-close, NOT the near-certain endgame ticks that inflate a whole-window
average to AUC~0.99. Independent units -> market-level bootstrap CIs.
Sessions (UTC hour of that earliest eval): asia=0-6, eu=7-13, us=14-23.

METRICS per session:
  base(NO%) : NO-win frequency (climatology a skill-LESS model would hit)
  mean_pred : avg predicted P(NO) at open
  feat_real : avg # of REAL (non-NaN) features  <-- DIRECT data-quality probe
  AUC [CI]  : rank discrimination at open (0.5 = no skill). Market bootstrap CI.
  BSS       : Brier Skill Score = 1 - Brier/(base*(1-base)); >0 beats base rate
  ECE       : expected calibration error (lower = better)

READS: if early AUC is ~0.55-0.65 and roughly EQUAL across sessions -> modest
real skill, no US concentration (hypothesis NOT supported). If still ~0.99 ->
leakage in features (investigate). If US AUC clearly > Asia/EU -> supports US
skill concentration.

CAVEATS: in-sample (model trained on these folds) -> absolute level optimistic,
but the US-vs-others RELATIVE read is robust. May training data, not the June
live decay. AUC is rank-based so the calibrator doesn't change it.

RUN from repo root with the venv (processes ~3.3 GB; a few minutes):
    .venv/bin/python -m scripts.recon_calibration_by_session
"""
from __future__ import annotations
import pickle
import sys
import time
from pathlib import Path

import numpy as np

MODEL = Path("data/v12_model.pkl")
CAL = Path("data/v12_calibrator.pkl")
CACHE = Path("data/v12_cache")
N_FOLDS = 5
N_BOOT = 500

TS_CANDIDATES = ["signal_ts", "open_ts", "ts", "close_ts", "label_close_ts"]
LABEL_CANDIDATES = ["label_no_wins", "no_wins", "label"]
MKT_CANDIDATES = ["market_ticker", "event_ticker", "ticker", "market", "event"]


def session_of(h):
    if h <= 6:
        return "asia"
    if h <= 13:
        return "eu"
    return "us"


def auc(y, p):
    """Rank-based AUC (tie-correct average ranks). nan if a class is empty."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    rsorted = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ps[j + 1] == ps[i]:
            j += 1
        rsorted[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    ranks = np.empty(n, dtype=float)
    ranks[order] = rsorted
    pos = y == 1
    npos = int(pos.sum())
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    return (ranks[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def boot_auc_ci(y, p, n=N_BOOT, seed=0):
    if len(y) < 8:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    N = len(y)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        a = auc(y[idx], p[idx])
        if a == a:
            vals.append(a)
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]


def metrics(y, p):
    N = len(y)
    base = float(y.mean())
    mp = float(p.mean())
    brier = float(np.mean((p - y) ** 2))
    unc = base * (1 - base)
    bss = (1 - brier / unc) if unc > 0 else float("nan")
    edges = np.linspace(0, 1, 11)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if m.any():
            ece += (m.sum() / N) * abs(float(p[m].mean()) - float(y[m].mean()))
    return base, mp, brier, bss, ece


# ---- load model + calibrator ----
with open(MODEL, "rb") as f:
    prod = pickle.load(f)
model = prod["model"]
feat = prod["feature_cols"]
print(f"model loaded: {len(feat)} features")

calib = None
try:
    from src.models.calibrator import PlattCalibrator
    calib = PlattCalibrator.load(CAL)
    print("calibrator loaded (predictions will be calibrated)")
except Exception as e:
    print("calibrator load failed -> using RAW preds (AUC is identical either way):", e)

import pandas as pd  # noqa: E402

mk = {}   # market_id -> {"p": earliest pred, "y": outcome, "s": session, "fr": featreal}
ts_col = label_col = mkt_col = None

for k in range(1, N_FOLDS + 1):
    p = CACHE / f"fold_{k}.pkl"
    if not p.is_file():
        print(f"MISSING {p} -> stopping.")
        sys.exit(1)
    t0 = time.monotonic()
    with open(p, "rb") as f:
        td = pickle.load(f)["test_df"]
    if k == 1:
        cols = list(td.columns)
        print(f"\nfold_1 has {len(td):,} rows, {len(cols)} columns")
        ts_col = next((c for c in TS_CANDIDATES if c in cols), None)
        label_col = next((c for c in LABEL_CANDIDATES if c in cols), None)
        mkt_col = next((c for c in MKT_CANDIDATES if c in cols), None)
        print(f"detected: ts_col={ts_col}  label_col={label_col}  mkt_col={mkt_col}")
        if ts_col is None or label_col is None:
            print("\nCannot find a timestamp and/or label column. Columns are:")
            print(cols)
            sys.exit(1)
        if mkt_col is None:
            print("(no market-id column -> per-ROW units; CIs optimistic)")
    X = td[feat].to_numpy(dtype=float)
    raw = model.predict_proba(X)[:, 1]
    pred = calib.transform(raw) if calib is not None else raw
    featreal = np.sum(~np.isnan(X), axis=1)
    ids = td[mkt_col].astype(str).to_numpy() if mkt_col is not None else np.array([f"f{k}r{i}" for i in range(len(td))])
    sub = pd.DataFrame({
        "mkt": ids,
        "ts": pd.to_datetime(td[ts_col], utc=True).to_numpy(),
        "pred": pred,
        "y": td[label_col].to_numpy(dtype=float),
        "fr": featreal,
    })
    # EARLIEST eval per market (near open) - the real skill test.
    first = sub.sort_values("ts").groupby("mkt", sort=False).first()
    for mktid, row in first.iterrows():
        if mktid not in mk:
            mk[mktid] = {"p": float(row["pred"]), "y": float(row["y"]),
                         "s": session_of(int(pd.Timestamp(row["ts"]).hour)), "fr": float(row["fr"])}
    print(f"  fold {k}: {len(sub):,} rows -> markets={len(mk):,}  ({time.monotonic()-t0:.0f}s)")
    del td, X, raw, pred, sub, first

# ---- per-market arrays ----
M_s = np.array([d["s"] for d in mk.values()])
M_p = np.array([d["p"] for d in mk.values()])
M_y = np.array([d["y"] for d in mk.values()])
M_f = np.array([d["fr"] for d in mk.values()])
print(f"\nTOTAL markets: {len(M_y):,}  (one EARLIEST-eval prediction per market)")

print()
print("== Session-stratified CALIBRATION (reconstructed, EARLIEST eval/market) ==")
print(f"unit = market | calibrated={'yes' if calib is not None else 'NO (raw)'} | bootstrap N={N_BOOT}")
print()
print(f"{'bucket':<10}{'N':>7}{'base%':>7}{'mean_p':>8}{'feat_real':>10}{'AUC':>7}{'   AUC 95% CI':>17}{'BSS':>8}{'ECE':>7}")
print("-" * 82)

res = {}
for label, sel in (("OVERALL", None), ("asia 0-6", "asia"), ("eu 7-13", "eu"), ("us 14-23", "us")):
    m = np.ones(len(M_y), bool) if sel is None else (M_s == sel)
    if m.sum() == 0:
        print(f"{label:<10}{0:>7}   (no markets)")
        continue
    y, p, fr = M_y[m], M_p[m], M_f[m]
    base, mp, brier, bss, ece = metrics(y, p)
    a = auc(y, p)
    lo, hi = boot_auc_ci(y, p)
    res[label] = (a, lo, hi, fr.mean())
    print(f"{label:<10}{m.sum():>7}{100*base:>6.0f}%{mp:>8.3f}{fr.mean():>10.1f}"
          f"{a:>7.3f}  [{lo:+.3f},{hi:+.3f}]{bss:>+8.3f}{ece:>7.3f}")

# ---- verdict ----
print()
us, asia, eu = res.get("us 14-23"), res.get("asia 0-6"), res.get("eu 7-13")
if us and asia and eu:
    us_a, us_lo, us_hi, us_fr = us
    others = max(asia[0], eu[0])
    if us_a > 0.9:
        print("AUC still ~>0.9 at OPEN -> that's implausibly high for a 15-min forecast;")
        print("suspect feature LEAKAGE (a feature peeking at the outcome). Investigate before")
        print("trusting any backtest edge. (Session comparison is moot until this is resolved.)")
    elif us_lo > 0.5 and (us_a - others) > 0.03:
        print("US has real EARLY discrimination (CI above 0.5) and beats Asia/EU -> SUPPORTS")
        print("US skill concentration (the data-quality story).")
    elif max(us_a, asia[0], eu[0]) > 0.53:
        print("Modest real skill, but ROUGHLY EQUAL across sessions -> does NOT support a US")
        print("data-quality advantage. US's live edge is more likely market/demand-side (retail")
        print("overpays the move in US hours), not the model being sharper in US.")
    else:
        print("Little discrimination at open in any session (AUC ~0.5) -> the early signal is")
        print("weak everywhere; the edge is a thin pricing premium, not strong directional skill.")
    print(f"feat_real: us {us_fr:.1f} | asia {asia[3]:.1f} | eu {eu[3]:.1f}  "
          f"({'US higher -> data-quality corroboration' if us_fr > max(asia[3], eu[3]) + 0.5 else 'flat -> no per-session data-quality gap'})")

print()
print("In-sample (optimistic absolute level); the US-vs-Asia/EU RELATIVE read is the point.")
print("May training data, not the June live decay. Sessions still prove out FORWARD before any live change.")
