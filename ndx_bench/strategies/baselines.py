"""Built-in Nasdaq-100 baseline strategies (technical + macro-adaptive)."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ndx_bench.strategy_api import LoadedStrategy


def strat_buy_hold(df: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=df.index, name="buy_hold")


def strat_sma200_binary(df: pd.DataFrame) -> pd.Series:
    out = (df["close"] > df["sma_200"]).astype(float)
    out[df["sma_200"].isna()] = np.nan
    return out.rename("sma200_binary")


def strat_sma_cross_50_200(df: pd.DataFrame) -> pd.Series:
    out = (df["sma_50"] > df["sma_200"]).astype(float)
    invalid = df["sma_50"].isna() | df["sma_200"].isna()
    out[invalid] = np.nan
    return out.rename("sma_cross_50_200")


def _apply_sma_score(df: pd.DataFrame, score_map: Dict[int, float], name: str) -> pd.Series:
    score = df["sma_score"]
    out = pd.Series(np.nan, index=df.index, dtype=float, name=name)
    valid = score.notna()
    s_int = score.round().astype("Int64")
    for k, v in score_map.items():
        out[valid & (s_int == k)] = v
    return out


def strat_three_line_unleveraged(df: pd.DataFrame) -> pd.Series:
    return _apply_sma_score(
        df,
        {0: 0.0, 1: 0.5, 2: 0.5, 3: 1.0, 4: 1.0, 5: 1.0},
        "three_line_unleveraged",
    )


def strat_three_line_leveraged(df: pd.DataFrame) -> pd.Series:
    return _apply_sma_score(
        df,
        {0: 0.0, 1: 0.7, 2: 0.7, 3: 1.3, 4: 1.4, 5: 1.4},
        "three_line_leveraged",
    )


def strat_macro_adaptive(df: pd.DataFrame) -> pd.Series:
    """Example 30y-compatible macro + trend strategy.

    Rules:
    - Base leverage from 5-pt SMA score: {0: 0.0, 1: 0.7, 2: 0.7, 3: 1.3, 4: 1.4, 5: 1.4}
    - Macro Risk Cap 1 (VIX spike): VIX > 35 or VIX 5d jump > 10 -> cap 0.5x
    - Macro Risk Cap 2 (Financial stress): NFCI > 0.5 -> cap 0.8x
    - Macro Risk Cap 3 (Bear / inverted curve): close < sma_200 and spread_10y3m < 0 -> cap 0.3x
    - Valuation boost: when sma_score >= 3 and pct_rank_10y < 25 -> allow up to 1.5x
    """
    lev = strat_three_line_leveraged(df).copy()

    if "pct_rank_10y" in df.columns:
        cheap_uptrend = (df["sma_score"] >= 3) & (df["pct_rank_10y"] < 25.0)
        lev = lev.where(~cheap_uptrend.fillna(False), 1.5)

    if "nfci" in df.columns:
        tight = df["nfci"] > 0.5
        lev = lev.where(~tight.fillna(False), lev.clip(upper=0.8))

    if "vix" in df.columns and "vix_5d_chg" in df.columns:
        panic = (df["vix"] > 35.0) | (df["vix_5d_chg"] > 10.0)
        lev = lev.where(~panic.fillna(False), lev.clip(upper=0.5))

    if "spread_10y3m" in df.columns:
        bear_inverted = (df["close"] < df["sma_200"]) & (df["spread_10y3m"] < 0.0)
        lev = lev.where(~bear_inverted.fillna(False), lev.clip(upper=0.3))

    return lev.rename("macro_adaptive")


BASELINE_STRATEGIES: List[LoadedStrategy] = [
    LoadedStrategy("buy_hold", "1.0x ^NDX Buy & Hold benchmark", ["close"], strat_buy_hold),
    LoadedStrategy("sma200_binary", "Close > SMA200 -> 1.0x else 0.0x", ["close", "sma_200"], strat_sma200_binary),
    LoadedStrategy("sma_cross_50_200", "SMA50 > SMA200 -> 1.0x else 0.0x", ["sma_50", "sma_200"], strat_sma_cross_50_200),
    LoadedStrategy("three_line_unleveraged", "5-pt SMA score {0, 0.5, 1.0}", ["sma_score"], strat_three_line_unleveraged),
    LoadedStrategy("three_line_leveraged", "5-pt SMA score {0, 0.7, 1.3, 1.4}", ["sma_score"], strat_three_line_leveraged),
    LoadedStrategy("macro_adaptive", "5-pt SMA + VIX / NFCI / 10Y-3M curve macro caps", ["close", "sma_200", "sma_score"], strat_macro_adaptive),
]


def get_baselines(names: Optional[List[str]] = None) -> List[LoadedStrategy]:
    if not names or names == ["all"]:
        return list(BASELINE_STRATEGIES)
    wanted = set(names)
    return [s for s in BASELINE_STRATEGIES if s.name in wanted]
