"""Defensive Strategy 1: Pure Inverse-Variance Volatility Management (Moreira-Muir).

First-principles basis:
- Volatility clusters far more predictably than returns; high realized variance regimes
  in Nasdaq-100 coincide with systemic crashes (1987, 2000-2002, 2008) while low-vol
  regimes generate the bulk of long-term compounding.
- Exact Moreira & Muir (2017, Journal of Finance) mean-variance scaling capped at 1.0x
  (pure downside reduction, no leverage): w_t = clip((TARGET_VOL / rvol_20)^2, 0.0, 1.0).
- 10% rebalancing deadband suppresses daily micro-churn (~1.2-2.1x/yr turnover).
- Designed & iterated strictly on pre-2016-11-30 data (most recent 10y held out OOS).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "def_01_invvar_pure"
DESCRIPTION = "Pure 1-param Inverse-Variance defense: min(1.0, (22% / rvol_20)^2) with 10% deadband"
REQUIRED_COLUMNS = ["close", "rvol_20"]

TARGET_VOL = 22.0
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


def generate_target_leverage(df: pd.DataFrame) -> pd.Series:
    rv20 = pd.to_numeric(df["rvol_20"], errors="coerce")
    raw = ((TARGET_VOL / rv20.clip(lower=TARGET_VOL)) ** 2.0).clip(0.0, 1.0)
    raw[rv20.isna()] = np.nan
    return _apply_deadband(raw)
