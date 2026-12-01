"""双资产策略（18% 目标波动）：只用纳指 + SGOV（短债现金管理）。

逻辑：
- 纳指腿：与积极档同口径，SMA 三线评分 >= 3 时按 18% / max(rvol_10, rvol_20) 动态缩放（上限 1.6x）；
  评分 1~2 保留 0.25x 底仓；评分 0 清仓。
- SGOV 腿：所有未投入纳指的闲置资金（max(0, 1.0 - w_ndx)）显式配置 SGOV（0-3M 美国短债 ETF；
  2020-05 上市前由 DTB3 扣 9bp 费率无缝衔接），与引擎 cash_yield 互斥、不重复计息。

运行方式：
    python3 -m ndx_bench.cli eval \
        --strategy strategies_user/return_stack_ndx_sgov.py \
        --rate-mode dynamic --borrow-spread 0.01 --cash-yield --max-leverage 3.0
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "return_stack_ndx_sgov_18"
DESCRIPTION = "纳指+SGOV（18%）：快波动率缩放纳指(18%,≤1.6x)，闲置资金全额停泊 SGOV 短债吃息"
REQUIRED_COLUMNS = [
    "close",
    "sma_score",
    "rvol_10",
    "rvol_20",
    "sgov_ret_1d",
]


def generate_target_weights(df: pd.DataFrame) -> pd.DataFrame:
    """Return daily target weights for NDX and SGOV (strict T+1 by engine)."""
    fast_vol = pd.concat([df["rvol_10"], df["rvol_20"]], axis=1).max(axis=1) / 100.0
    score = df["sma_score"]
    vol_w = (0.18 / fast_vol.replace(0.0, np.nan)).clip(lower=0.0, upper=1.6)

    w_ndx = pd.Series(0.0, index=df.index, dtype=float)
    w_ndx = w_ndx.where(~score.isin([1.0, 2.0]), 0.25)
    w_ndx = w_ndx.where(~(score >= 3.0), vol_w.fillna(0.0))
    w_ndx[score.isna() | fast_vol.isna()] = 0.0

    # Park all uninvested cash (< 1.0x) into SGOV; 0.0 when NDX uses leverage (> 1.0x)
    w_sgov = (1.0 - w_ndx).clip(lower=0.0)

    return pd.DataFrame(
        {
            "ndx": w_ndx,
            "sgov": w_sgov,
        },
        index=df.index,
    )
