"""Offensive Strategy 5: Orthogonal Tri-Engine Offensive Ensemble.

Pure offensive overlay: exposure in [1.0, MAX_LEVERAGE] (never reduces below 1.0x).
First-principles basis:
- Equal-weight (1/3 + 1/3 + 1/3) ensemble of three orthogonal offensive engines:
  1) Engine 1 — Pure Low-Vol Hysteresis (off_02_lowvol_hyst: rvol_20 20%/24%)
  2) Engine 2 — Trend + Post-Drawdown Right-Side Thrust (off_03_trend_recovery)
  3) Engine 3 — Macro-Liquidity Tailwind + Momentum (off_04_macro_tailwind)
- Diversifies across volatility, price-structure, and macro regimes so no single regime
  quirk (e.g. prolonged curve inversion or brief vol spike) shuts off all offensive alpha.
- Designed & locked strictly on pre-2016-11-30 data (most recent 10y held out OOS).
"""

from __future__ import annotations

import importlib.util
import os
import numpy as np
import pandas as pd

NAME = "off_05_tri_offensive"
DESCRIPTION = "Equal-weight 3-engine offensive ensemble: LowVol Hyst + TrendRecovery + MacroTailwind (default 1.4x)"
REQUIRED_COLUMNS = [
    "close",
    "sma_50",
    "sma_200",
    "roc_20",
    "roc_120",
    "from_high_1y_pct",
    "rvol_20",
    "nfci",
    "baa10y_spread",
    "spread_10y3m",
]

DEFAULT_MAX_LEVERAGE = 1.4
DEADBAND = 0.15


def _load_sibling(filename: str):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    spec = importlib.util.spec_from_file_location(os.path.splitext(filename)[0], path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load sibling module {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    u1 = _load_sibling("off_02_lowvol_hyst.py").generate_offensive_intensity(df)
    u2 = _load_sibling("off_03_trend_recovery.py").generate_offensive_intensity(df)
    u3 = _load_sibling("off_04_macro_tailwind.py").generate_offensive_intensity(df)
    raw = (u1 + u2 + u3) / 3.0
    return _apply_deadband(raw.clip(0.0, 1.0).rename(f"{NAME}_intensity"))


def generate_target_leverage(df: pd.DataFrame, max_leverage: float = DEFAULT_MAX_LEVERAGE) -> pd.Series:
    u = generate_offensive_intensity(df)
    return (1.0 + (float(max_leverage) - 1.0) * u).rename(NAME)
