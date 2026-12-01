"""Offensive Strategy 1: Time-Series Momentum (6M/12M TSMOM) + Crisis-Vol Shutoff.

Pure offensive overlay: exposure in [1.0, MAX_LEVERAGE] (never reduces below 1.0x).
First-principles basis:
- Moskowitz, Ooi & Pedersen (2012, JFE) Time-Series Momentum applied to ^NDX net of
  dynamic borrowing hurdle (us3m + 1.5% spread).
- Weekly evaluation (Friday) suppresses daily noise; immediate daily crisis-volatility
  shutoff (rvol_20 > 32%) turns leverage back to 1.0x before crash variance drag compounds.
- Designed & locked strictly on pre-2016-11-30 data (most recent 10y held out OOS).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "off_01_tsmom_6m12m"
DESCRIPTION = "Pure offensive 6M/12M TSMOM vs borrow hurdle + 32% crisis-vol shutoff (default ceiling 1.4x)"
REQUIRED_COLUMNS = ["close", "roc_120", "roc_252", "rvol_20", "us3m"]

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
    """Return causal offensive intensity u_t in [0.0, 1.0]."""
    roc120 = pd.to_numeric(df["roc_120"], errors="coerce")
    roc252 = pd.to_numeric(df["roc_252"], errors="coerce")
    rv20 = pd.to_numeric(df["rvol_20"], errors="coerce")
    borrow_ann = pd.to_numeric(df["us3m"], errors="coerce").fillna(3.0) + 1.5

    m6 = (roc120 > borrow_ann * 0.5).astype(float)
    m12 = (roc252 > borrow_ann).astype(float)
    raw = _weekly_ffill(0.65 * m6 + 0.35 * m12)
    raw = raw.where(rv20 <= CRISIS_VOL_CAP, 0.0)
    raw[roc252.isna() | rv20.isna()] = 0.0
    return _apply_deadband(raw.clip(0.0, 1.0).rename(f"{NAME}_intensity"))


def generate_target_leverage(df: pd.DataFrame, max_leverage: float = DEFAULT_MAX_LEVERAGE) -> pd.Series:
    u = generate_offensive_intensity(df)
    return (1.0 + (float(max_leverage) - 1.0) * u).rename(NAME)
