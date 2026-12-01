"""示例用户策略模板：趋势 + 波动率 + 宏观信用利差过滤。

运行方式：
    python3 -m ndx_bench.cli eval --strategy strategies_user/template_strategy.py
"""

from __future__ import annotations

import pandas as pd

NAME = "user_template_trend_macro"
DESCRIPTION = "SMA200 趋势底仓 + 10Y-3M 利率倒挂/Baa 信用利差/VIX 恐慌风控"
REQUIRED_COLUMNS = ["close", "sma_50", "sma_200", "vix", "spread_10y3m", "baa10y_spread"]


def generate_target_leverage(df: pd.DataFrame) -> pd.Series:
    # 基础趋势仓位：站上 SMA200 给 1.2x，双均线多头再稳健持有，破线降为 0.3x
    lev = pd.Series(0.3, index=df.index, dtype=float)
    uptrend = (df["close"] > df["sma_200"]) & (df["sma_50"] > df["sma_200"])
    neutral = (df["close"] > df["sma_200"]) & ~uptrend
    lev = lev.where(~neutral.fillna(False), 1.0)
    lev = lev.where(~uptrend.fillna(False), 1.2)

    # 宏观风控 1：VIX 恐慌（> 32）时封顶 0.5x
    vix_high = df["vix"] > 32.0
    lev = lev.where(~vix_high.fillna(False), lev.clip(upper=0.5))

    # 宏观风控 2：信用利差飙升（Baa-10Y > 3.5%）或曲线倒挂且破年线时清空杠杆
    credit_stress = df["baa10y_spread"] > 3.5
    recession_bear = (df["spread_10y3m"] < 0.0) & (df["close"] < df["sma_200"])
    lev = lev.where(~(credit_stress | recession_bear).fillna(False), lev.clip(upper=0.2))

    # 预热期返回 NaN（引擎自动处理为 0）
    lev[df["sma_200"].isna()] = float("nan")
    return lev.rename(NAME)
