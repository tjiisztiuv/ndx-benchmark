"""Defensive Strategy 4: Macro-Credit-Rate Stress Shield + Downside Inverse-Variance.

First-principles basis:
- Combines two complementary defense horizons:
  1) Fast shock absorber: Dual-horizon Downside Inverse-Variance (tv=22%) cuts immediately
     during sudden liquidity crashes before monthly/weekly macro data updates.
  2) Slow regime shield: 4-factor causal, publication-lagged FRED Macro Stress Score
     (100% 30y coverage since 1985):
       - Financial conditions: NFCI > 0 or 13w jump > +0.35
       - Credit stress: Baa-10Y spread > 1y MA + 0.35%
       - Recession / curve: 10Y-3M inverted within last 12m OR Sahm >= 0.5
       - Rate shock: 10Y Treasury yield up > +1.0% over 6m (valuation/inflation bear detector)
- Healthy macro (stress=0) prevents brittle SMA200 whipsaws during mid-cycle bull pullbacks;
  confirmed macro stress (>=2) combined with price below SMA200 cuts decisively to 0.0x,
  with fast 0.50x re-entry once price reclaims SMA50 and realized vol cools (<30%).
- Designed & iterated strictly on pre-2016-11-30 data (most recent 10y held out OOS).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "def_04_macro_credit_vol"
DESCRIPTION = "4-factor FRED Macro Stress Shield (NFCI/Baa/10Y-3M/Sahm/RateShock) + Downside InvVar (tv=22%)"
REQUIRED_COLUMNS = [
    "close",
    "sma_50",
    "sma_200",
    "rvol_20",
    "nfci",
    "baa10y_spread",
    "us10y",
    "spread_10y3m",
    "sahm_diff",
]

TARGET_DVOL = 22.0
DEADBAND = 0.10


def _weekly_ffill_bool(cond: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    is_fri = pd.Series(index.weekday == 4, index=index)
    vals = pd.Series(np.where(is_fri, cond.astype(float), np.nan), index=index)
    return vals.ffill().fillna(0.0) > 0.5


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
    close = pd.to_numeric(df["close"], errors="coerce")
    sma50 = pd.to_numeric(df["sma_50"], errors="coerce")
    sma200 = pd.to_numeric(df["sma_200"], errors="coerce")
    rv20 = pd.to_numeric(df["rvol_20"], errors="coerce")
    nfci = pd.to_numeric(df["nfci"], errors="coerce")
    baa = pd.to_numeric(df["baa10y_spread"], errors="coerce")
    us10y = pd.to_numeric(df["us10y"], errors="coerce")
    sp10y3m = pd.to_numeric(df["spread_10y3m"], errors="coerce")
    sahm = pd.to_numeric(df["sahm_diff"], errors="coerce")

    ret = close.pct_change()
    neg = ret.clip(upper=0.0)
    d20 = np.sqrt(2.0 * (neg ** 2).rolling(20, min_periods=15).mean() * 252.0) * 100.0
    d60 = np.sqrt(2.0 * (neg ** 2).rolling(60, min_periods=40).mean() * 252.0) * 100.0
    dvol = 0.65 * d20 + 0.35 * d60
    base = ((TARGET_DVOL / dvol.clip(lower=TARGET_DVOL)) ** 2.0).clip(0.0, 1.0)

    m_nfci = (nfci > 0.0) | ((nfci - nfci.shift(63)) > 0.35)
    baa_ma252 = baa.rolling(252, min_periods=120).mean()
    m_credit = (baa - baa_ma252) > 0.35
    inv_recent = (sp10y3m < 0.0).rolling(252, min_periods=1).max() > 0
    m_recess = inv_recent | (sahm >= 0.5)
    m_rate = (us10y - us10y.shift(126)) > 1.0

    stress = (
        m_nfci.fillna(False).astype(int)
        + m_credit.fillna(False).astype(int)
        + m_recess.fillna(False).astype(int)
        + m_rate.fillna(False).astype(int)
    )

    bear_trend_w = _weekly_ffill_bool(close < sma200, df.index)
    high_stress_w = _weekly_ffill_bool(stress >= 2, df.index)
    mod_stress_bear_w = _weekly_ffill_bool((stress == 1) & (close < sma200) & (sma50 < sma200), df.index)
    rebound_w = _weekly_ffill_bool((close > sma50) & (rv20 < 30.0), df.index)

    cap_high = pd.Series(np.where(rebound_w, 0.50, 0.0), index=df.index)
    raw = base.where(~(bear_trend_w & high_stress_w), np.minimum(base, cap_high))
    raw = raw.where(~mod_stress_bear_w, np.minimum(raw, 0.35))
    raw[sma200.isna() | dvol.isna()] = np.nan
    return _apply_deadband(raw)
