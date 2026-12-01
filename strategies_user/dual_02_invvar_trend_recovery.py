"""Dual-Side Strategy 2: Inverse-Variance Defense + Dual-Engine Trend/Recovery Offense.

Zero-retune multiplicative composition of two independently 10y-OOS-validated modules:
- Defense leg (def_01_invvar_pure): rvol_20 > 22% -> inverse-variance scaling
  clip((22% / rvol_20)^2, 0.0, 1.0) with 10% deadband.
- Offense leg (off_03_trend_recovery): weekly dual-engine signal combining
  Engine A (post-drawdown right-side thrust) + Engine B (secular bull trend SMA50>SMA200
  & ROC_120>0), with daily crisis-vol shutoff (rvol_20 > 32%).
- Multiplicative composition: w_t = w_def * (1.0 + (L - 1.0) * u_off), allowing early
  post-crash trend thrusts to smoothly lift exposure while still scaling down in crashes.

Pure ^NDX price/vol, zero macro dependency, 100% 40y coverage.
Supports ceiling L in {1.2, 1.4, 2.0} (default 1.4x).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "dual_02_invvar_trend_recovery"
DESCRIPTION = "Multiplicative dual-side: Inverse-Variance defense (def_01) x Dual-Engine Trend/Recovery offense (off_03), default 1.4x"
REQUIRED_COLUMNS = ["close", "sma_50", "sma_200", "roc_20", "roc_120", "from_high_1y_pct", "rvol_20"]

DEFAULT_MAX_LEVERAGE = 1.4
DEF_TARGET_VOL = 22.0
DEF_DEADBAND = 0.10
OFF_CRISIS_VOL_CAP = 32.0
OFF_DEADBAND = 0.20


def _defense_weight(rv20: pd.Series) -> pd.Series:
    raw = ((DEF_TARGET_VOL / rv20.clip(lower=DEF_TARGET_VOL)) ** 2.0).clip(0.0, 1.0)
    raw[rv20.isna()] = np.nan
    arr = raw.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan)
    cur = np.nan
    for i, val in enumerate(arr):
        if np.isnan(val):
            continue
        if (
            np.isnan(cur)
            or abs(val - cur) >= DEF_DEADBAND
            or (val == 0.0 and cur > 0.0)
            or (val == 1.0 and cur < 1.0 and abs(1.0 - cur) >= DEF_DEADBAND * 0.5)
        ):
            cur = round(float(val), 2)
        out[i] = cur
    return pd.Series(out, index=rv20.index)


def _offense_intensity(df: pd.DataFrame) -> pd.Series:
    c = pd.to_numeric(df["close"], errors="coerce")
    s50 = pd.to_numeric(df["sma_50"], errors="coerce")
    s200 = pd.to_numeric(df["sma_200"], errors="coerce")
    rv20 = pd.to_numeric(df["rvol_20"], errors="coerce")
    roc20 = pd.to_numeric(df["roc_20"], errors="coerce")
    roc120 = pd.to_numeric(df["roc_120"], errors="coerce")
    dd1y = pd.to_numeric(df["from_high_1y_pct"], errors="coerce")

    thrust = (c > s50) & (roc20 > 0.0) & ((dd1y < -8.0) | (c < s200)) & (rv20 < 30.0)
    bull_calm = (s50 > s200) & (roc120 > 0.0) & (rv20 < 26.0)
    bull_mod = (s50 > s200) & (roc120 > 0.0) & (rv20 >= 26.0) & (rv20 < OFF_CRISIS_VOL_CAP)

    raw_daily = pd.Series(0.0, index=df.index)
    raw_daily = raw_daily.where(~bull_mod, 0.5)
    raw_daily = raw_daily.where(~(bull_calm | thrust), 1.0)

    is_fri = pd.Series(df.index.weekday == 4, index=df.index)
    raw = raw_daily.where(is_fri).ffill()
    raw = raw.where(rv20 <= OFF_CRISIS_VOL_CAP, 0.0)
    raw[s200.isna() | rv20.isna()] = 0.0

    arr = raw.clip(0.0, 1.0).to_numpy(dtype=float)
    out = np.zeros(len(arr), dtype=float)
    cur = 0.0
    for i, val in enumerate(arr):
        if np.isnan(val):
            cur = 0.0
        elif (
            abs(val - cur) >= OFF_DEADBAND
            or (val == 0.0 and cur > 0.0)
            or (val == 1.0 and cur < 1.0 and abs(1.0 - cur) >= OFF_DEADBAND * 0.5)
        ):
            cur = round(float(val), 2)
        out[i] = cur
    return pd.Series(out, index=df.index)


def generate_target_leverage(df: pd.DataFrame, max_leverage: float = DEFAULT_MAX_LEVERAGE) -> pd.Series:
    """Compute causal T+1 target leverage in [0.0, max_leverage]."""
    rv20 = pd.to_numeric(df["rvol_20"], errors="coerce")
    w_def = _defense_weight(rv20)
    u_off = _offense_intensity(df)
    lev = float(max_leverage)
    w = w_def * (1.0 + (lev - 1.0) * u_off)
    w[w_def.isna()] = np.nan
    return w.clip(0.0, lev).rename(NAME)
