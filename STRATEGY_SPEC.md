# 策略提交与 Markdown 转译规范（STRATEGY_SPEC）

本评测框架支持两种方式提交纳指 100（`^NDX`）回测策略：
1. **直接提交 Python 策略文件（`.py`）** —— 放入 `strategies_user/` 或任意路径，直接运行评测。
2. **提交策略说明文档（`.md`）** —— 用自然语言 / 规则表格描述信号、仓位与风控，由 Agent 按本规范转译为 `.py` 文件后执行回测与基准对比。

---

## 一、Python 策略文件契约

策略文件需定义以下接口之一（推荐使用函数式）：

```python
import pandas as pd

NAME = "my_strategy"
DESCRIPTION = "简述策略核心逻辑"
REQUIRED_COLUMNS = ["close", "sma_200", "vix"]  # 声明依赖列，跑前自动校验

def generate_target_leverage(df: pd.DataFrame) -> pd.Series:
    """
    输入:
        df: 完整历史主宽表（升序 DatetimeIndex，覆盖 1985-10-01 至今）。
            所有列已按 ^NDX 交易日历严格对齐且施加公布滞后。
    输出:
        pd.Series: 每日目标杠杆倍数（float，如 0.0=空仓, 1.0=满仓, 1.4=1.4x 杠杆）。
                   - NaN 自动视为 0.0（预热期空仓）
                   - 引擎自动执行 T+1（t 日收盘信号决定 t+1 日实际持仓）
    禁止:
        - 严禁使用 df.shift(-k)、全局分位数（未滚动）、bfill() 等未来函数！
        - 框架会自动执行因果截断对比（Look-ahead Check）。
    """
    ...
```

### 可用数据字典（已全部对齐到 `^NDX` 交易日）

| 类别 | 列名 | 起始年份 | 说明 |
|---|---|---|---|
| **基础行情** | `open`, `high`, `low`, `close`, `volume`, `ret_1d`, `log_ret_1d` | 1985-10 | `^NDX` 双源校验日 K |
| **均线趋势** | `sma_20`, `sma_50`, `sma_100`, `sma_200`, `sma_250`, `ema_12`, `ema_26`, `sma200_slope_20d`, `sma_score` | 1985-10 | `sma_score` 为 0~5 五线评分 |
| **动量震荡** | `rsi_7`, `rsi_14`, `macd`, `macd_signal`, `macd_hist`, `roc_20`, `roc_60`, `roc_120`, `roc_252` | 1985-10 | 全量历史预热，无冷启动缺失 |
| **回撤/分位** | `ath`, `drawdown`, `high_252d`, `low_252d`, `from_high_1y_pct`, `from_low_1y_pct`, `ma250_dev_pct`, `pct_rank_10y` | 1985-10 | `pct_rank_10y` 为因果 10 年滚动分位 |
| **实际波动率** | `rvol_10`, `rvol_20`, `rvol_30`, `rvol_60`, `rvol_252`, `rvol_30_pct_rank_10y` | 1985-10 | 年化实际波动率（%） |
| **跨资产** | `spx_close`, `ndx_spx_ratio`, `ndx_spx_roc60`, `dxy`, `dxy_roc60` | 1985-10 | 30 年全覆盖 |
| **跨资产(ETF/商品/债)** | `qqq_adj_close`, `qqq_ret_1d`, `gold`, `gold_ret_1d`, `gld_adj_close`, `gld_ret_1d`, `vustx_adj_close`, `bond_ret_1d`, `sgov_adj_close`, `sgov_ret_1d`, `wti_oil` | 1986~2020 | `vustx`（1986+）与 `sgov_ret_1d`（上市前由 `us3m-9bp` 衔接）均 30 年全覆盖 |

> **多资产策略扩展**：若策略同时配置多个资产（如纳指 + 黄金 + 长债 / SGOV），可定义 `generate_target_weights(df) -> pd.DataFrame`，列名为资产键（支持 `ndx`、`qqq`、`gold`、`gld`、`bond`、`sgov`），引擎按严格 T+1、总敞口融资与单腿换手之和统一清算，且同样执行多资产 Look-ahead 因果自检。
| **波动率情绪** | `vix`, `vix_sma20`, `vix_5d_chg`, `vega_guard_ratio`, `vix_pct_rank_5y` | 1990-01 | **30 年全覆盖** |
| **波动率(中期)** | `vxn`, `vix3m`, `vix_term_ratio` | 2001 / 2006 | 10y 全覆盖；20y/30y 早期为 NaN |
| **利率与利差** | `us10y`, `us2y`, `us3m`, `fed_funds`, `spread_10y2y`, `spread_10y3m` | 1985-10 | **30 年全覆盖**（FRED DGS10/DGS2/DTB3） |
| **信用与金融压力** | `baa10y_spread`, `nfci`, `stlfsi` | 1985~1993 | **30 年全覆盖**（周/月度均已施加公布滞后） |
| **通胀/就业/流动性** | `cpi_yoy`, `unrate`, `sahm_diff`, `icsa_4w_ma`, `m2_yoy`, `real_rate_proxy` | 1985-10 | **30 年全覆盖**（均已施加公布滞后 +35~55d） |
| **TIPS/联储资产** | `real_rate_10y`, `breakeven_10y`, `walcl_yoy` | 2003 | 20 年/10 年全覆盖 |

---

## 二、Markdown 策略文档（`.md`）编写建议

如果直接提交 `.md` 策略文档，建议包含以下 4 个小节，Agent 即可无歧义转译为 `.py` 并运行 10y/20y/30y 对比回测：

1. **策略名称与核心思想**
2. **输入指标与信号定义**（明确阈值、窗口长度；如用到 30 年回测，说明早期缺失指标如 `vix3m` 的降级规则）
3. **目标仓位 / 杠杆映射规则**（如 `0.0x ~ 1.5x` 分档表或连续公式）
4. **风控叠加规则（如有）**（如回撤封顶、VIX 恐慌减仓、利率倒挂降杠杆等）
