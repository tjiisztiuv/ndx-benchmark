"""Vectorized daily backtest engine with T+1 execution, leverage financing, and window slicing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from ndx_bench.calendar_align import window_start_date


@dataclass(frozen=True)
class BacktestConfig:
    """Backtest execution and cost assumptions."""

    min_leverage: float = 0.0
    max_leverage: float = 2.0
    rate_mode: str = "fixed"  # "fixed" | "dynamic"
    financing_rate: float = 0.05
    borrow_spread: float = 0.015
    cash_yield: bool = False
    cost_bps: float = 0.0
    trading_days: int = 252


@dataclass
class BacktestResult:
    """Single-strategy, single-window backtest output."""

    strategy_name: str
    window_label: str
    start_date: str
    end_date: str
    equity: pd.Series
    applied_leverage: pd.Series
    target_leverage: pd.Series
    strategy_returns: pd.Series
    benchmark_returns: pd.Series
    daily_turnover: pd.Series


def _resolve_annual_borrow_rate(df: pd.DataFrame, cfg: BacktestConfig) -> np.ndarray:
    n = len(df)
    if cfg.rate_mode == "dynamic" and "us3m" in df.columns:
        rf = pd.to_numeric(df["us3m"], errors="coerce").to_numpy(dtype=float) / 100.0
        rf = np.where(np.isnan(rf), max(0.0, cfg.financing_rate - cfg.borrow_spread), rf)
        return np.maximum(0.0, rf + cfg.borrow_spread)
    return np.full(n, cfg.financing_rate, dtype=float)


def _resolve_annual_cash_rate(df: pd.DataFrame, cfg: BacktestConfig) -> np.ndarray:
    n = len(df)
    if not cfg.cash_yield or "us3m" not in df.columns:
        return np.zeros(n, dtype=float)
    rf = pd.to_numeric(df["us3m"], errors="coerce").to_numpy(dtype=float) / 100.0
    return np.where(np.isnan(rf), 0.0, np.maximum(0.0, rf))


def run_backtest_window(
    master_df: pd.DataFrame,
    raw_target_leverage: pd.Series,
    *,
    strategy_name: str,
    years: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    window_label: Optional[str] = None,
    config: Optional[BacktestConfig] = None,
) -> BacktestResult:
    """Run T+1 vectorized backtest on a target window (10y / 20y / 30y / full / custom dates).

    ``raw_target_leverage`` should be computed on the full ``master_df`` so all rolling
    indicators have full warmup before slicing to the target window.
    """
    cfg = config or BacktestConfig()
    if master_df.empty:
        raise ValueError("master_df is empty.")

    target_full = raw_target_leverage.reindex(master_df.index).astype(float)
    target_full = target_full.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    target_full = target_full.clip(lower=cfg.min_leverage, upper=cfg.max_leverage)

    end_dt = master_df.index.max()
    if start_date is not None or end_date is not None:
        mask = pd.Series(True, index=master_df.index)
        if start_date is not None:
            mask &= master_df.index >= pd.Timestamp(start_date)
        if end_date is not None:
            mask &= master_df.index <= pd.Timestamp(end_date)
        win_df = master_df.loc[mask]
        win_target = target_full.loc[mask]
        s_tag = pd.Timestamp(start_date).strftime("%Y%m%d") if start_date else "start"
        e_tag = pd.Timestamp(end_date).strftime("%Y%m%d") if end_date else "end"
        win_label = window_label or f"{s_tag}~{e_tag}"
    elif years is not None:
        start_dt = window_start_date(end_dt, years)
        mask = master_df.index >= start_dt
        win_df = master_df.loc[mask]
        win_target = target_full.loc[mask]
        win_label = window_label or f"{years}y"
    else:
        win_df = master_df
        win_target = target_full
        win_label = window_label or "full"

    if len(win_df) < 2:
        raise ValueError(f"Window {win_label} has fewer than 2 trading days.")

    close = win_df["close"].to_numpy(dtype=float)
    n = len(close)

    asset_ret = np.zeros(n, dtype=float)
    asset_ret[1:] = close[1:] / close[:-1] - 1.0

    tgt = win_target.to_numpy(dtype=float)
    applied = np.zeros(n, dtype=float)
    applied[0] = tgt[0]
    applied[1:] = tgt[:-1]  # Strict T+1 execution

    turnover = np.zeros(n, dtype=float)
    turnover[1:] = np.abs(applied[1:] - applied[:-1])

    borrow_rates = _resolve_annual_borrow_rate(win_df, cfg)
    cash_rates = _resolve_annual_cash_rate(win_df, cfg)

    borrow_cost = np.maximum(0.0, applied - 1.0) * (borrow_rates / cfg.trading_days)
    cash_income = np.maximum(0.0, np.minimum(1.0, 1.0 - applied)) * (cash_rates / cfg.trading_days)
    trade_cost = turnover * (cfg.cost_bps / 10000.0)

    strat_ret = applied * asset_ret + cash_income - borrow_cost - trade_cost
    strat_ret[0] = 0.0

    equity = np.cumprod(1.0 + strat_ret)
    idx = win_df.index

    return BacktestResult(
        strategy_name=strategy_name,
        window_label=win_label,
        start_date=idx[0].strftime("%Y-%m-%d"),
        end_date=idx[-1].strftime("%Y-%m-%d"),
        equity=pd.Series(equity, index=idx, name="equity"),
        applied_leverage=pd.Series(applied, index=idx, name="applied_leverage"),
        target_leverage=pd.Series(tgt, index=idx, name="target_leverage"),
        strategy_returns=pd.Series(strat_ret, index=idx, name="strategy_return"),
        benchmark_returns=pd.Series(asset_ret, index=idx, name="benchmark_return"),
        daily_turnover=pd.Series(turnover, index=idx, name="turnover"),
    )
