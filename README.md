# ndx-benchmark — 纳指 100（^NDX）多周期策略评测框架

面向 **10 年 / 20 年 / 30 年 / 全量（1985-10 至今）** 的纳斯达克 100（`^NDX`）策略回测评测平台，内置**严格交易日历对齐且无未来函数的宏观与跨资产信号宽表**、T+1 杠杆融资回测引擎、6 个经典基准策略与自动化对比报告生成。

---

## 核心特性

1. **健全的纳指 100 全量数据（1985-10-01 至今，40+ 年）**
   - 通过 Yahoo Finance v8 Chart API 拉取 `^NDX` 全量日 K（10,300+ 交易日），并用 `akshare` 新浪美股接口（`.NDX`）对最近窗口做双源收盘价交叉校验与补洞（`ndx_source` 逐行留痕）。
   - 在全量历史上预计算技术趋势（SMA 20/50/100/200/250、EMA 12/26、`sma_score` 0-5）、动量（RSI 7/14、MACD、ROC 20/60/120/252）、因果分位（10 年滚动 `pct_rank_10y`）与实际波动率（20/30/60/252D），确保 10y/20y/30y 窗口首日即完成预热。
2. **宏观 & 跨资产信号严格对齐 `^NDX` 交易日历（零未来函数）**
   - **唯一主日历**：以 `^NDX` 真实美股交易日作为唯一主索引。
   - **公布滞后（Publication Lag）+ 单向 `merge_asof(..., direction="backward")`**：
     - 市场日频（`^VIX`, `^GSPC`, `DXY`, `DGS10`, `DGS2`, `DTB3`, `T10Y2Y`）：`lag=0`
     - 周频宏观（`NFCI`, `STLFSI4`, `ICSA`）：`lag=+5d`；美联储资产负债表 `WALCL`：`lag=+1d`
     - 月频宏观（`BAA10YM`, `UNRATE`, `CPIAUCSL`, `M2SL`）：分别施加 `+35d` ~ `+55d` 公布滞后，确保历史回测第 `t` 天读到的宏观值在现实中确已公开发布，绝不使用 `bfill` 或未来值。
   - 提供 **30 年全覆盖核心宏观集**（VIX 1990+、10Y/2Y/3M 利率与利差 1985+、Baa 信用利差 1985+、NFCI 1985+、STLFSI 1993+、CPI YoY/失业率/萨姆代理/初请失业金/M2 YoY/DXY/SPX 1985+）。
3. **用户策略评测与基准对比（支持 `.py` 与 `.md`）**
   - 提交一个 `.py` 策略文件即可一键对比 **10y / 20y / 30y** 表现（或给策略 `.md` 文档，按 [STRATEGY_SPEC.md](STRATEGY_SPEC.md) 实现后跑测）。
   - 内置因果截断检验（Look-ahead Self-Check）：自动比对截断历史与全量历史的信号一致性，防止未来函数混入。
   - 输出 Markdown 综合报告（含与 Buy & Hold 超额收益、危机情景压测：2000 互联网泡沫 / 2008 次贷 / 2020 新冠 / 2022 加息熊市、宏观覆盖率审计）、CSV 明细及 log 净值/回撤对比图。

---

## 快速开始

```bash
# 1. 同步并构建 ^NDX + 宏观对齐主数据集（data/ndx_master.csv）
python3 -m ndx_bench.cli sync

# 2. 查看数据集列与 10y/20y/30y 覆盖率
python3 -m ndx_bench.cli inspect

# 3. 评测用户策略（默认回测 10y, 20y, 30y, 20250101~20261130 并与全部内置基准对比）
python3 -m ndx_bench.cli eval --strategy strategies_user/template_strategy.py

# 4. 可选：自定义回测区间、动态融资利率（DTB3 + 1.5% 利差）、现金生息与交易滑点
python3 -m ndx_bench.cli eval \
  --strategy strategies_user/template_strategy.py \
  --windows 10y,20y,30y,20250101~20261130,full \
  --rate-mode dynamic --borrow-spread 0.015 --cash-yield --cost-bps 5
```

---

## 内置基准策略

| 策略名 | 逻辑说明 |
|---|---|
| `buy_hold` | 恒定 `1.0x` 持有 `^NDX` |
| `sma200_binary` | `Close > SMA200` 满仓 `1.0x`，否则空仓 `0.0x` |
| `sma_cross_50_200` | `SMA50 > SMA200` 满仓 `1.0x`，否则空仓 `0.0x` |
| `three_line_unleveraged` | 5 点 SMA 评分映射 `{0:0, 1-2:0.5, 3-5:1.0}` |
| `three_line_leveraged` | 5 点 SMA 评分推荐杠杆 `{0:0, 1-2:0.7, 3:1.3, 4-5:1.4}` |
| `macro_adaptive` | 5 点 SMA + VIX 恐慌封顶 + NFCI 紧缩封顶 + 10Y-3M 倒挂熊市封顶 + 低估区适度加杠杆 |

---

## 目录结构

```
ndx-benchmark/
├── ndx_bench/
│   ├── calendar_align.py   # 交易日历与无未来函数滞后对齐引擎
│   ├── sources.py          # Yahoo Chart API + akshare(.NDX) 双源校验 + FRED 拉取
│   ├── dataset.py          # 主宽表构建与覆盖率审计
│   ├── engine.py           # 向量化回测引擎（T+1 / 固定或动态融资 / 现金利息 / 滑点）
│   ├── metrics.py          # CAGR / Sharpe / Sortino / MaxDD / 水下天数 / 危机压测
│   ├── strategy_api.py     # 用户策略加载器与 Look-ahead 自检
│   ├── report.py           # Markdown 报告 + CSV + PNG 图表
│   ├── cli.py              # CLI 入口 (sync / inspect / eval)
│   └── strategies/         # 内置基准策略
├── strategies_user/        # 提交用户 .py 或 .md 策略的目录
├── tests/                  # 单元测试
├── STRATEGY_SPEC.md        # 策略接口与 .md 转译规范
└── pyproject.toml
```

## 运行测试

```bash
python3 -m unittest discover -s tests -v
```
