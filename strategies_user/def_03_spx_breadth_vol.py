"""Defensive Strategy 3: Cross-Asset Broad-Market (SPX) Breadth + Downside Inverse-Variance.

First-principles basis:
- ^NDX is concentrated and high-beta (~1.3-1.5x ^GSPC vol), causing frequent narrow
  sector pullbacks (14-17%) while the broader US equity market stays intact.
- Using S&P 500 (^GSPC) weekly confirmed Death Cross (SPX < SPX_SMA200 & SPX_SMA50 < SPX_SMA200)
  as a systemic bear-market cap filters out NDX-only whipsaws while capping exposure
  hard (0.10x) during broad systemic bear markets (1987, 1990, 2000-02, 2007-09).
- Fast partial re-entry (0.50x) activates once BOTH SPX and NDX reclaim their 50d SMAs
  with calmed realized volatility (<30%).
- Base exposure uses smooth dual-horizon downside inverse-variance (tv=22%) to cushion
  sudden liquidity crashes before slow moving averages cross.
- Designed & iterated strictly on pre-2016-11-30 data (most recent 10y held out OOS).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "def_03_spx_breadth_vol"
DESCRIPTION = "SPX weekly systemic bear gate + dual-horizon Downside Inverse-Variance base (tv=22%)"
REQUIRED_COLUMNS = ["close", "sma_50", "rvol_20", "spx_close"]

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
    rv20 = pd.to_numeric(df["rvol_20"], errors="coerce")
    spx = pd.to_numeric(df["spx_close"], errors="coerce")

    ret = close.pct_change()
    neg = ret.clip(upper=0.0)
    d20 = np.sqrt(2.0 * (neg ** 2).rolling(20, min_periods=15).mean() * 252.0) * 100.0
    d60 = np.sqrt(2.0 * (neg ** 2).rolling(60, min_periods=40).mean() * 252.0) * 100.0
    dvol = 0.65 * d20 + 0.35 * d60
    base = ((TARGET_DVOL / dvol.clip(lower=TARGET_DVOL)) ** 2.0).clip(0.0, 1.0)

    spx_s50 = spx.rolling(50, min_periods=50).mean()
    spx_s200 = spx.rolling(200, min_periods=200).mean()

    spx_bear_w = _weekly_ffill_bool((spx < spx_s200) & (spx_s50 < spx_s200), df.index)
    rebound_w = _weekly_ffill_bool((spx > spx_s50) & (close > sma50) & (rv20 < 30.0), df.index)

    cap = pd.Series(np.where(rebound_w, 0.50, 0.10), index=df.index)
    raw = base.where(~spx_bear_w, np.minimum(base, cap))
    raw[spx_s200.isna() | dvol.isna()] = np.nan
    return _apply_deadband(raw)
