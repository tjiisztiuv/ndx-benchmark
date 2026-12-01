"""Offensive Strategy 4: Macro-Liquidity Tailwind + Momentum Offensive Overlay.

Pure offensive overlay: exposure in [1.0, MAX_LEVERAGE] (never reduces below 1.0x).
First-principles basis:
- Borrowing at (us3m + 1.5%) generates the highest Sharpe when financial conditions are
  supportive and credit/curve stress is absent (avoiding late-cycle liquidity squeezes):
  3 causal, 100% 30y-covered, publication-lagged FRED tailwinds:
    1) Financial conditions loose: NFCI < 0.0
    2) Credit spreads calm: Baa-10Y spread < 1y MA + 0.25%
    3) Yield curve normal: spread_10y3m > 0.0
  Score 3 -> 1.0 intensity, Score 2 -> 0.6 intensity, Score <= 1 -> 0.0.
- Gated by positive momentum (ROC_120 > 0 OR early right-side reclaim Close > SMA50 &
  ROC_20 > 0 & rvol_20 < 25%) evaluated weekly, plus daily 30% vol emergency shutoff.
- Designed & locked strictly on pre-2016-11-30 data (most recent 10y held out OOS).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "off_04_macro_tailwind"
DESCRIPTION = "Pure offensive 3-factor FRED Macro-Liquidity Tailwind + Momentum + 30% vol shutoff (default 1.4x)"
REQUIRED_COLUMNS = ["close", "sma_50", "sma_200", "roc_20", "roc_120", "rvol_20", "nfci", "baa10y_spread", "spread_10y3m"]

DEFAULT_MAX_LEVERAGE = 1.4
CRISIS_VOL_CAP = 30.0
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
    nfci = pd.to_numeric(df["nfci"], errors="coerce")
    baa = pd.to_numeric(df["baa10y_spread"], errors="coerce")
    sp10y3m = pd.to_numeric(df["spread_10y3m"], errors="coerce")

    baa_ma252 = baa.rolling(252, min_periods=120).mean()
    t_nfci = (nfci < 0.0).fillna(False).astype(float)
    t_credit = ((baa - baa_ma252) < 0.25).fillna(False).astype(float)
    t_curve = (sp10y3m > 0.0).fillna(False).astype(float)
    macro_score = t_nfci + t_credit + t_curve

    mom_ok = (roc120 > 0.0) | ((c > s50) & (roc20 > 0.0) & (rv20 < 25.0))
    m_map = macro_score.map({3.0: 1.0, 2.0: 0.6, 1.0: 0.0, 0.0: 0.0}).fillna(0.0)
    raw_daily = m_map.where(mom_ok, 0.0)
    raw = _weekly_ffill(raw_daily)
    raw = raw.where(rv20 <= CRISIS_VOL_CAP, 0.0)
    raw[s200.isna() | rv20.isna()] = 0.0
    return _apply_deadband(raw.clip(0.0, 1.0).rename(f"{NAME}_intensity"))


def generate_target_leverage(df: pd.DataFrame, max_leverage: float = DEFAULT_MAX_LEVERAGE) -> pd.Series:
    u = generate_offensive_intensity(df)
    return (1.0 + (float(max_leverage) - 1.0) * u).rename(NAME)
