"""Offensive Strategy 2: Pure Low-Volatility Hysteresis Band (rvol_20 <= 20% ON, >= 24% OFF).

Pure offensive overlay: exposure in [1.0, MAX_LEVERAGE] (never reduces below 1.0x).
First-principles basis:
- Leverage suffers quadratic variance drag (0.5 * L^2 * sigma^2). Turning offensive leverage
  ON only during calm realized volatility (<= 20%) and OFF when vol expands (>= 24%)
  captures both steady low-vol bull compounding AND quiet post-crash bottoming/recoveries
  without lagging moving averages.
- Hysteresis band (20% / 24%) mirrors def_01_invvar_pure's 22% midpoint seamlessly while
  cutting turnover by >60% vs single-threshold switching.
- Designed & locked strictly on pre-2016-11-30 data (most recent 10y held out OOS).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "off_02_lowvol_hyst"
DESCRIPTION = "Pure offensive Low-Vol Hysteresis: rvol_20 <= 20% ON, >= 24% OFF (default ceiling 1.4x)"
REQUIRED_COLUMNS = ["close", "rvol_20"]

DEFAULT_MAX_LEVERAGE = 1.4
VOL_ON = 20.0
VOL_OFF = 24.0


def generate_offensive_intensity(df: pd.DataFrame) -> pd.Series:
    """Return causal offensive intensity u_t in {0.0, 1.0}."""
    rv = pd.to_numeric(df["rvol_20"], errors="coerce").to_numpy(dtype=float)
    out = np.zeros(len(rv), dtype=float)
    state = 0.0
    for i, v in enumerate(rv):
        if np.isnan(v):
            state = 0.0
        elif v <= VOL_ON:
            state = 1.0
        elif v >= VOL_OFF:
            state = 0.0
        out[i] = state
    return pd.Series(out, index=df.index, name=f"{NAME}_intensity")


def generate_target_leverage(df: pd.DataFrame, max_leverage: float = DEFAULT_MAX_LEVERAGE) -> pd.Series:
    u = generate_offensive_intensity(df)
    return (1.0 + (float(max_leverage) - 1.0) * u).rename(NAME)
