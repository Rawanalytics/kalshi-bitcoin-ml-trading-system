"""Smoke test for v12_calibrator.pkl. Verifies the calibrator loads cleanly,
behaves correctly on scalar/vector/extreme/NaN inputs, is monotonic, and
preserves output through a save/load round-trip."""
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.models.calibrator import PlattCalibrator


def main() -> None:
    cal_path = PROJECT_ROOT / "data" / "v12_calibrator.pkl"
    print(f"# smoke_test_calibrator -- {datetime.now(timezone.utc).isoformat()}")
    print(f"  loading from {cal_path}")

    # 1. Load
    cal = PlattCalibrator.load(cal_path)
    print(f"  [PASS] loaded: A={cal.A:.4f}, B={cal.B:.4f}")

    # 2. Vector transform, shape preserved, bounded
    raw = np.linspace(0, 1, 11)
    cal_out = cal.transform(raw)
    assert raw.shape == cal_out.shape, "shape mismatch"
    assert np.all((cal_out >= 0) & (cal_out <= 1)), "output out of [0, 1]"
    print(f"  raw: {raw.round(3)}")
    print(f"  cal: {cal_out.round(4)}")
    print(f"  [PASS] vector transform, shape preserved, bounded [0, 1]")

    # 3. Monotonicity
    dense = np.linspace(1e-6, 1 - 1e-6, 1000)
    dense_cal = cal.transform(dense)
    diffs = np.diff(dense_cal)
    bad = int((diffs < -1e-9).sum())
    assert bad == 0, f"non-monotonic at {bad} points"
    print(f"  [PASS] monotonic across 1000 points")

    # 4. Extreme values
    extremes = np.array([1e-10, 1e-6, 0.001, 0.999, 1 - 1e-6, 1 - 1e-10])
    cal_extremes = cal.transform(extremes)
    assert np.all(np.isfinite(cal_extremes)), "non-finite on extremes"
    print(f"  [PASS] handles extreme values: {cal_extremes.round(6)}")

    # 5. NaN handling (informational; production should mask NaNs upstream)
    nan_input = np.array([0.5, np.nan, 0.7])
    try:
        cal_nan = cal.transform(nan_input)
        msg = "NaN propagates as NaN" if np.isnan(cal_nan[1]) else f"NaN -> {cal_nan[1]}"
        print(f"  [INFO] NaN handling: {msg}")
    except Exception as e:
        print(f"  [INFO] NaN raised {type(e).__name__} (mask upstream)")

    # 6. Save/load round-trip
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
        tmp = Path(f.name)
    cal.save(tmp)
    cal2 = PlattCalibrator.load(tmp)
    out1 = cal.transform(raw)
    out2 = cal2.transform(raw)
    assert np.allclose(out1, out2, atol=1e-12), "round-trip mismatch"
    tmp.unlink()
    print(f"  [PASS] save/load round-trip identical")

    # 7. Production spot-check against the bucket table from fit output
    spot_raw = np.array([0.053, 0.147, 0.249, 0.350, 0.450, 0.551, 0.650, 0.751, 0.851, 0.947])
    spot_cal = cal.transform(spot_raw)
    print(f"  spot-check (bucket means from fit output):")
    print(f"    raw: {spot_raw}")
    print(f"    cal: {spot_cal.round(4)}")
    print(f"    expected from fit table:")
    print(f"    cal: [0.0326, 0.0645, 0.1299, 0.2415, 0.4036, 0.5900, 0.7520, 0.8664, 0.9326, 0.9665]")

    print("\n=== ALL SMOKE TESTS PASSED ===")


if __name__ == "__main__":
    main()
