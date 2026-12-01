"""三资产波动率缩放趋势叠加策略（积极档 18 / 12 / 7）：纳指 + 黄金 + 长期美债。

运行方式：
    python3 -m ndx_bench.cli eval \
        --strategy strategies_user/return_stack_3asset_aggressive.py \
        --rate-mode dynamic --borrow-spread 0.01 --cash-yield --max-leverage 3.0
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "return_stack_3asset_18_12_7"
DESCRIPTION = "三资产叠加积极档（18/12/7）：快波动率缩放纳指(18%,≤1.6x) + 趋势黄金(12%,≤0.8x) + 非加息趋势长债(7%,≤0.5x)"
REQUIRED_COLUMNS = [
    "close",
    "sma_score",
    "rvol_10",
    "rvol_20",
    "gold",
    "gld_adj_close",
    "vustx_adj_close",
    "us10y",
]


def _ndx_leg_weight(df: pd.DataFrame, vol_target: float = 0.18, max_w: float = 1.6) -> pd.Series:
    fast_vol = pd.concat([df["rvol_10"], df["rvol_20"]], axis=1).max(axis=1) / 100.0
    score = df["sma_score"]
    vol_w = (vol_target / fast_vol.replace(0.0, np.nan)).clip(lower=0.0, upper=max_w)

    w = pd.Series(0.0, index=df.index, dtype=float)
    w = w.where(~score.isin([1.0, 2.0]), 0.25)
    w = w.where(~(score >= 3.0), vol_w.fillna(0.0))
    w[score.isna() | fast_vol.isna()] = 0.0
    return w


def _gold_leg_weight(df: pd.DataFrame, vol_target: float = 0.12, max_w: float = 0.8) -> pd.Series:
    # Prefer GLD Adj Close post-2004-11; seamlessly fall back to COMEX Gold (GC=F) prior to GLD inception
    gld = pd.to_numeric(df["gld_adj_close"], errors="coerce")
    fut = pd.to_numeric(df["gold"], errors="coerce")

    gld_up = gld > gld.rolling(50, min_periods=50).mean()
    fut_up = fut > fut.rolling(50, min_periods=50).mean()
    gold_up = gld_up.where(gld.notna(), fut_up).fillna(False)

    gld_vol = gld.pct_change().rolling(20, min_periods=20).std() * np.sqrt(252.0)
    fut_vol = fut.pct_change().rolling(20, min_periods=20).std() * np.sqrt(252.0)
    gold_vol = gld_vol.where(gld_vol.notna(), fut_vol)

    w = (vol_target / gold_vol.replace(0.0, np.nan)).clip(lower=0.0, upper=max_w)
    w = w.where(gold_up, 0.0).fillna(0.0)
    return w


def _bond_leg_weight(df: pd.DataFrame, vol_target: float = 0.07, max_w: float = 0.5) -> pd.Series:
    bond = pd.to_numeric(df["vustx_adj_close"], errors="coerce")
    us10y = pd.to_numeric(df["us10y"], errors="coerce")

    bond_up = bond > bond.rolling(100, min_periods=100).mean()
    rate_not_rising = us10y <= us10y.rolling(100, min_periods=100).mean()
    bond_vol = bond.pct_change().rolling(20, min_periods=20).std() * np.sqrt(252.0)

    active = (bond_up & rate_not_rising).fillna(False)
    w = (vol_target / bond_vol.replace(0.0, np.nan)).clip(lower=0.0, upper=max_w)
    w = w.where(active, 0.0).fillna(0.0)
    return w


def generate_target_weights(df: pd.DataFrame) -> pd.DataFrame:
    """Return daily target asset weights (engine enforces strict T+1 execution)."""
    return pd.DataFrame(
        {
            "ndx": _ndx_leg_weight(df, vol_target=0.18, max_w=1.6),
            "gold": _gold_leg_weight(df, vol_target=0.12, max_w=0.8),
            "bond": _bond_leg_weight(df, vol_target=0.07, max_w=0.5),
        },
        index=df.index,
    )
