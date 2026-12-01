"""双资产波动率缩放趋势叠加策略（18 / 7）：只用纳指 + 长期美债。

运行方式：
    python3 -m ndx_bench.cli eval \
        --strategy strategies_user/return_stack_ndx_bond.py \
        --rate-mode dynamic --borrow-spread 0.01 --cash-yield --max-leverage 3.0
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "return_stack_ndx_bond_18_7"
DESCRIPTION = "双资产叠加（18/7，仅纳指+长债）：快波动率缩放纳指(18%,≤1.6x) + 非加息趋势长债(7%,≤0.5x)"
REQUIRED_COLUMNS = [
    "close",
    "sma_score",
    "rvol_10",
    "rvol_20",
    "vustx_adj_close",
    "us10y",
]


def generate_target_weights(df: pd.DataFrame) -> pd.DataFrame:
    """Return daily target weights for NDX and Long-Term Treasury Bond (strict T+1 by engine)."""
    # 1. NDX trend + fast-volatility leg (18% target vol, cap 1.6x)
    fast_vol = pd.concat([df["rvol_10"], df["rvol_20"]], axis=1).max(axis=1) / 100.0
    score = df["sma_score"]
    vol_w = (0.18 / fast_vol.replace(0.0, np.nan)).clip(lower=0.0, upper=1.6)

    w_ndx = pd.Series(0.0, index=df.index, dtype=float)
    w_ndx = w_ndx.where(~score.isin([1.0, 2.0]), 0.25)
    w_ndx = w_ndx.where(~(score >= 3.0), vol_w.fillna(0.0))
    w_ndx[score.isna() | fast_vol.isna()] = 0.0

    # 2. Long-Term Treasury leg (7% target vol, cap 0.5x, active only when Bond > SMA100 & 10Y <= SMA100)
    bond = pd.to_numeric(df["vustx_adj_close"], errors="coerce")
    us10y = pd.to_numeric(df["us10y"], errors="coerce")
    bond_up = bond > bond.rolling(100, min_periods=100).mean()
    rate_not_rising = us10y <= us10y.rolling(100, min_periods=100).mean()
    bond_vol = bond.pct_change().rolling(20, min_periods=20).std() * np.sqrt(252.0)

    active_bond = (bond_up & rate_not_rising).fillna(False)
    w_bond = (0.07 / bond_vol.replace(0.0, np.nan)).clip(lower=0.0, upper=0.5)
    w_bond = w_bond.where(active_bond, 0.0).fillna(0.0)

    return pd.DataFrame(
        {
            "ndx": w_ndx,
            "bond": w_bond,
        },
        index=df.index,
    )
