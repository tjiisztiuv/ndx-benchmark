"""Defensive Strategy 5: Tri-Pillar Orthogonal Defensive Ensemble.

First-principles basis:
- Equal-weight (1/3 + 1/3 + 1/3) ensemble of three distinct defensive risk engines:
  1) Pillar 1 — Return-Distribution Tail Risk (def_02_downside_semivar)
  2) Pillar 2 — Cross-Asset Broad-Market Breadth (def_03_spx_breadth_vol)
  3) Pillar 3 — Macro / Credit / Rate Regime (def_04_macro_credit_vol)
- Every crisis archetype (flash liquidity shock, valuation bubble unwind, credit/recession
  bear, inflation/rate-hike bear) is covered by at least two pillars, while false alarms
  in any single pillar are automatically diluted by 2/3.
- Designed & iterated strictly on pre-2016-11-30 data (most recent 10y held out OOS).
"""

from __future__ import annotations

import importlib.util
import os
import numpy as np
import pandas as pd

NAME = "def_05_tri_pillar_ensemble"
DESCRIPTION = "Equal-weight 3-pillar defensive ensemble: Downside SemiVar + SPX Breadth + Macro Stress Shield"
REQUIRED_COLUMNS = [
    "close",
    "sma_50",
    "sma_200",
    "rvol_20",
    "spx_close",
    "nfci",
    "baa10y_spread",
    "us10y",
    "spread_10y3m",
    "sahm_diff",
]

DEADBAND = 0.10


def _load_sibling(filename: str):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    spec = importlib.util.spec_from_file_location(os.path.splitext(filename)[0], path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load sibling module {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    p1 = _load_sibling("def_02_downside_semivar.py").generate_target_leverage(df)
    p2 = _load_sibling("def_03_spx_breadth_vol.py").generate_target_leverage(df)
    p3 = _load_sibling("def_04_macro_credit_vol.py").generate_target_leverage(df)
    raw = (p1 + p2 + p3) / 3.0
    raw[p1.isna() | p2.isna() | p3.isna()] = np.nan
    return _apply_deadband(raw)
