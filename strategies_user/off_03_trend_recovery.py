"""Offensive Strategy 3: Dual-Engine Trend + Post-Drawdown Right-Side Recovery Thrust.

Pure offensive overlay: exposure in [1.0, MAX_LEVERAGE] (never reduces below 1.0x).
First-principles basis:
- Combines the two highest risk-adjusted offensive regimes identified in 1986-2016 IS:
  1) Engine A (Post-Drawdown Right-Side Thrust): after a meaningful reset (>8% below 1y
     high or below SMA200), price reclaims SMA50 with positive 20d momentum and non-crisis
     volatility (rvol_20 < 30%) -> captures explosive early bull recoveries before SMA50>SMA200.
  2) Engine B (Secular Bull Trend): SMA50 > SMA200 and ROC_120 > 0, full intensity when
     rvol_20 < 26%, half intensity in [26%, 32%].
- Immediate daily crisis-vol shutoff when rvol_20 > 32%.
- Designed & locked strictly on pre-2016-11-30 data (most recent 10y held out OOS).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "off_03_trend_recovery"
DESCRIPTION = "Pure offensive dual-engine: Secular Bull Trend + Post-Drawdown Right-Side Thrust (default 1.4x)"
REQUIRED_COLUMNS = ["close", "sma_50", "sma_200", "roc_20", "roc_120", "from_high_1y_pct", "rvol_20"]

DEFAULT_MAX_LEVERAGE = 1.4
CRISIS_VOL_CAP = 32.0
DEADBAND = 0.20


def _weekly_ffill(s: pd.Series) -> pd.Series:
    is_fri = pd.Series(s.index.weekday == 4, index=s.index)
    return s.where(is_fri).ffill()


def _apply_deadband(s: pd.Series, tol: float = DEADBAND) -> pd.Series:
    arr = s.to_numpy(dtype=float)
    out = np.zeros(len(arr), dtype=float)
    cur = 0.0
    for i, val in enumerate(arr):
        if np.isnan(val):
            cur = 0.0
        elif (
            abs(val - cur) >= tol
            or (val == 0.0 and cur > 0.0)
            or (val == 1.0 and cur < 1.0 and abs(1.0 - cur) >= tol * 0.5)
        ):
            cur = round(float(val), 2)
        out[i] = cur
    return pd.Series(out, index=s.index, name=s.name)


def generate_offensive_intensity(df: pd.DataFrame) -> pd.Series:
    c = pd.to_numeric(df["close"], errors="coerce")
    s50 = pd.to_numeric(df["sma_50"], errors="coerce")
    s200 = pd.to_numeric(df["sma_200"], errors="coerce")
    rv20 = pd.to_numeric(df["rvol_20"], errors="coerce")
    roc20 = pd.to_numeric(df["roc_20"], errors="coerce")
    roc120 = pd.to_numeric(df["roc_120"], errors="coerce")
    dd1y = pd.to_numeric(df["from_high_1y_pct"], errors="coerce")

    thrust = (c > s50) & (roc20 > 0.0) & ((dd1y < -8.0) | (c < s200)) & (rv20 < 30.0)
    bull_calm = (s50 > s200) & (roc120 > 0.0) & (rv20 < 26.0)
    bull_mod = (s50 > s200) & (roc120 > 0.0) & (rv20 >= 26.0) & (rv20 < CRISIS_VOL_CAP)

    raw_daily = pd.Series(0.0, index=df.index)
    raw_daily = raw_daily.where(~bull_mod, 0.5)
    raw_daily = raw_daily.where(~(bull_calm | thrust), 1.0)
    raw = _weekly_ffill(raw_daily)
    raw = raw.where(rv20 <= CRISIS_VOL_CAP, 0.0)
    raw[s200.isna() | rv20.isna()] = 0.0
    return _apply_deadband(raw.clip(0.0, 1.0).rename(f"{NAME}_intensity"))


def generate_target_leverage(df: pd.DataFrame, max_leverage: float = DEFAULT_MAX_LEVERAGE) -> pd.Series:
    u = generate_offensive_intensity(df)
    return (1.0 + (float(max_leverage) - 1.0) * u).rename(NAME)
