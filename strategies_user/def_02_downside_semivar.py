"""Defensive Strategy 2: Dual-Horizon Downside Semi-Variance Defense.

First-principles basis:
- Symmetric volatility penalizes violent upside recoveries and bull melt-ups equally with
  crashes. Downside semideviation isolates strictly negative daily return variance,
  scaled by sqrt(2) to match total-volatility units under symmetry.
- Blending 20-day (fast crash response) and 60-day (regime persistence) downside
  semideviation prevents premature re-entry during brief bear-market lulls (e.g. 2000-02)
  without introducing lagging moving-average whipsaws.
- Pure price/return-distribution signal, zero macro dependency, 100% 40y coverage.
- Designed & iterated strictly on pre-2016-11-30 data (most recent 10y held out OOS).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "def_02_downside_semivar"
DESCRIPTION = "Dual-horizon Downside Semi-Variance (0.65*DVol20 + 0.35*DVol60), inverse-variance scaled (tv=21%)"
REQUIRED_COLUMNS = ["close"]

TARGET_DVOL = 21.0
DEADBAND = 0.10


def _apply_deadband(series: pd.Series, tol: float = DEADBAND) -> pd.Series:
    arr = series.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan)
    cur = np.nan
    for i, val in enumerate(arr):
        if np.isnan(val):
            continue
        if (
            np.isnan(cur)
            or abs(val - cur) >= tol
            or (val == 0.0 and cur > 0.0)
            or (val == 1.0 and cur < 1.0 and abs(1.0 - cur) >= tol * 0.5)
        ):
            cur = round(float(val), 2)
        out[i] = cur
    return pd.Series(out, index=series.index, name=NAME)


def compute_blended_downside_vol(close: pd.Series) -> pd.Series:
    ret = pd.to_numeric(close, errors="coerce").pct_change()
    neg = ret.clip(upper=0.0)
    d20 = np.sqrt(2.0 * (neg ** 2).rolling(20, min_periods=15).mean() * 252.0) * 100.0
    d60 = np.sqrt(2.0 * (neg ** 2).rolling(60, min_periods=40).mean() * 252.0) * 100.0
    return 0.65 * d20 + 0.35 * d60


def generate_target_leverage(df: pd.DataFrame) -> pd.Series:
    dvol = compute_blended_downside_vol(df["close"])
    raw = ((TARGET_DVOL / dvol.clip(lower=TARGET_DVOL)) ** 2.0).clip(0.0, 1.0)
    raw[dvol.isna()] = np.nan
    return _apply_deadband(raw)
