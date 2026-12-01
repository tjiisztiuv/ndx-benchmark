"""Performance, risk, turnover, and historical crisis stress metrics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ndx_bench.engine import BacktestResult

# Major Nasdaq-100 stress episodes (start, end, label)
CRISIS_EPISODES: List[Tuple[str, str, str]] = [
    ("2000-03-27", "2002-10-09", "DotCom_2000_2002"),
    ("2007-10-31", "2009-03-09", "GFC_2007_2009"),
    ("2020-02-19", "2020-03-23", "COVID_2020"),
    ("2021-11-19", "2022-12-28", "RateHike_2022"),
]


def calc_cagr(equity: pd.Series, trading_days: int = 252) -> float:
    n = len(equity) - 1
    if n <= 0 or equity.iloc[0] <= 0:
        return float("nan")
    years = n / float(trading_days)
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)


def calc_annual_vol(returns: pd.Series, trading_days: int = 252) -> float:
    if len(returns) < 2:
        return float("nan")
    return float(returns.std(ddof=0) * np.sqrt(trading_days))


def calc_sharpe(
    equity: pd.Series,
    returns: pd.Series,
    *,
    rf_annual: float = 0.02,
    rf_series: Optional[pd.Series] = None,
    trading_days: int = 252,
) -> float:
    if rf_series is not None:
        rf_daily = pd.to_numeric(rf_series, errors="coerce").reindex(returns.index).fillna(rf_annual * 100.0) / 100.0 / trading_days
        excess = returns - rf_daily
        vol = calc_annual_vol(excess, trading_days=trading_days)
        if vol == 0 or np.isnan(vol):
            return float("nan")
        ann_excess = float(excess.mean() * trading_days)
        return ann_excess / vol

    vol = calc_annual_vol(returns, trading_days=trading_days)
    if vol == 0 or np.isnan(vol):
        return float("nan")
    return (calc_cagr(equity, trading_days=trading_days) - rf_annual) / vol


def calc_sortino(
    equity: pd.Series,
    returns: pd.Series,
    *,
    rf_annual: float = 0.02,
    trading_days: int = 252,
) -> float:
    downside = np.minimum(0.0, returns.to_numpy(dtype=float))
    down_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(trading_days))
    if down_dev == 0 or np.isnan(down_dev):
        return float("nan")
    return (calc_cagr(equity, trading_days=trading_days) - rf_annual) / down_dev


def calc_drawdown_stats(equity: pd.Series) -> Dict[str, Any]:
    """Compute MaxDD, peak/trough/recovery dates, and longest underwater duration."""
    if equity.empty:
        return {"max_dd": float("nan"), "peak_date": None, "trough_date": None, "recovery_date": None, "max_underwater_days": 0}

    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    trough_date = dd.idxmin()
    max_dd = float(dd.loc[trough_date])

    peak_slice = equity.loc[:trough_date]
    peak_date = peak_slice.idxmax()

    post_trough = equity.loc[trough_date:]
    recovered = post_trough[post_trough >= equity.loc[peak_date]]
    recovery_date = recovered.index[0].strftime("%Y-%m-%d") if not recovered.empty else None

    # Longest underwater streak in trading days
    underwater = dd < 0
    max_streak = 0
    cur_streak = 0
    for flag in underwater.to_numpy():
        if flag:
            cur_streak += 1
            if cur_streak > max_streak:
                max_streak = cur_streak
        else:
            cur_streak = 0

    return {
        "max_dd": max_dd,
        "peak_date": peak_date.strftime("%Y-%m-%d"),
        "trough_date": trough_date.strftime("%Y-%m-%d"),
        "recovery_date": recovery_date,
        "max_underwater_days": int(max_streak),
    }


def calc_period_win_rate(returns: pd.Series, freq: str) -> float:
    nav = (1.0 + returns).cumprod()
    resampled = nav.resample(freq).last()
    if len(resampled) < 2:
        return float("nan")
    pct = resampled.pct_change().dropna()
    if pct.empty:
        return float("nan")
    return float((pct > 0).mean())


def calc_crisis_performance(result: BacktestResult) -> Dict[str, Dict[str, float]]:
    """Evaluate strategy return and max drawdown during major historical crises."""
    out: Dict[str, Dict[str, float]] = {}
    eq = result.equity
    bh_eq = (1.0 + result.benchmark_returns).cumprod()
    for start_s, end_s, label in CRISIS_EPISODES:
        sub = eq.loc[(eq.index >= start_s) & (eq.index <= end_s)]
        if len(sub) < 10:
            continue
        bh_sub = bh_eq.loc[sub.index]
        sub_norm = sub / sub.iloc[0]
        bh_norm = bh_sub / bh_sub.iloc[0]
        out[label] = {
            "strat_ret_pct": round(float((sub_norm.iloc[-1] - 1.0) * 100.0), 2),
            "bh_ret_pct": round(float((bh_norm.iloc[-1] - 1.0) * 100.0), 2),
            "strat_dd_pct": round(float((sub_norm / sub_norm.cummax() - 1.0).min() * 100.0), 2),
            "bh_dd_pct": round(float((bh_norm / bh_norm.cummax() - 1.0).min() * 100.0), 2),
        }
    return out


def summarize_result(
    result: BacktestResult,
    *,
    rf_series: Optional[pd.Series] = None,
    trading_days: int = 252,
) -> Dict[str, Any]:
    """Produce a comprehensive metrics dictionary for one backtest result."""
    eq = result.equity
    ret = result.strategy_returns
    dd_stats = calc_drawdown_stats(eq)
    cagr = calc_cagr(eq, trading_days=trading_days)
    vol = calc_annual_vol(ret, trading_days=trading_days)
    sharpe_2pct = calc_sharpe(eq, ret, rf_annual=0.02, trading_days=trading_days)
    sharpe_dyn = (
        calc_sharpe(eq, ret, rf_series=rf_series, trading_days=trading_days)
        if rf_series is not None
        else float("nan")
    )
    sortino = calc_sortino(eq, ret, rf_annual=0.02, trading_days=trading_days)
    calmar = cagr / abs(dd_stats["max_dd"]) if dd_stats["max_dd"] not in (0.0, float("nan")) and not np.isnan(dd_stats["max_dd"]) else float("nan")
    ann_turnover = float(result.daily_turnover.mean() * trading_days)

    return {
        "strategy": result.strategy_name,
        "window": result.window_label,
        "start_date": result.start_date,
        "end_date": result.end_date,
        "n_days": int(len(eq)),
        "total_return": float(eq.iloc[-1] - 1.0),
        "final_nav": float(eq.iloc[-1]),
        "cagr": cagr,
        "ann_vol": vol,
        "sharpe_2pct": sharpe_2pct,
        "sharpe_dyn_rf": sharpe_dyn,
        "sortino": sortino,
        "max_dd": dd_stats["max_dd"],
        "calmar": calmar,
        "peak_date": dd_stats["peak_date"],
        "trough_date": dd_stats["trough_date"],
        "recovery_date": dd_stats["recovery_date"],
        "max_underwater_days": dd_stats["max_underwater_days"],
        "monthly_win_rate": calc_period_win_rate(ret, "ME"),
        "yearly_win_rate": calc_period_win_rate(ret, "YE"),
        "avg_leverage": float(result.applied_leverage.mean()),
        "max_leverage_used": float(result.applied_leverage.max()),
        "ann_turnover": ann_turnover,
        "crises": calc_crisis_performance(result),
    }


def annual_returns_series(result: BacktestResult) -> pd.Series:
    """Compute calendar-year returns for a backtest result."""
    nav = (1.0 + result.strategy_returns).cumprod()
    # Include base 1.0 at start of each year
    yearly = nav.resample("YE").last()
    prev = yearly.shift(1).fillna(1.0)
    ret = yearly / prev - 1.0
    ret.index = ret.index.year
    return ret.rename(result.strategy_name)
