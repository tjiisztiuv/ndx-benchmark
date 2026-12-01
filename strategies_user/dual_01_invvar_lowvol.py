"""Dual-Side Strategy 1: Pure Volatility Regime Dual-Engine (def_01_invvar_pure + off_02_lowvol_hyst).

Zero-retune orthogonal composition of two independently 10y-OOS-validated modules:
- Defense leg (def_01_invvar_pure): rvol_20 > 22% -> inverse-variance scaling
  clip((22% / rvol_20)^2, 0.0, 1.0) with 10% rebalancing deadband.
- Offense leg (off_02_lowvol_hyst): rvol_20 <= 20% ON, >= 24% OFF hysteresis band.
- Defense-first priority: leverage > 1.0x is permitted ONLY when defense leg is 1.00x
  (never borrow on margin while actively de-risking).

Single indicator (rvol_20), zero moving averages, zero macro dependency, 100% 40y coverage.
Supports ceiling L in {1.2, 1.4, 2.0} (default 1.4x).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "dual_01_invvar_lowvol"
DESCRIPTION = "Pure rvol_20 dual-side strategy: Inverse-Variance defense (>22%) + Low-Vol hysteresis offense (<=20%/24%), default 1.4x"
REQUIRED_COLUMNS = ["close", "rvol_20"]

DEFAULT_MAX_LEVERAGE = 1.4
DEF_TARGET_VOL = 22.0
DEF_DEADBAND = 0.10
OFF_VOL_ON = 20.0
OFF_VOL_OFF = 24.0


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


def _offense_intensity(rv20: pd.Series) -> pd.Series:
    rv = rv20.to_numpy(dtype=float)
    out = np.zeros(len(rv), dtype=float)
    state = 0.0
    for i, v in enumerate(rv):
        if np.isnan(v):
            state = 0.0
        elif v <= OFF_VOL_ON:
            state = 1.0
        elif v >= OFF_VOL_OFF:
            state = 0.0
        out[i] = state
    return pd.Series(out, index=rv20.index)


def generate_target_leverage(df: pd.DataFrame, max_leverage: float = DEFAULT_MAX_LEVERAGE) -> pd.Series:
    """Compute causal T+1 target leverage in [0.0, max_leverage]."""
    rv20 = pd.to_numeric(df["rvol_20"], errors="coerce")
    w_def = _defense_weight(rv20)
    u_off = _offense_intensity(rv20)
    lev = float(max_leverage)
    # Defense-first: only allow leverage > 1.0 when defense leg is fully invested (1.0)
    w = w_def.where(w_def < 0.99, 1.0 + (lev - 1.0) * u_off)
    w[w_def.isna()] = np.nan
    return w.clip(0.0, lev).rename(NAME)
