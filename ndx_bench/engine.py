"""Vectorized daily backtest engine with T+1 execution, leverage financing, and window slicing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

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
    applied_weights: Optional[pd.DataFrame] = None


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


def _resolve_asset_return_array(win_df: pd.DataFrame, asset_key: str, ndx_ret: np.ndarray) -> np.ndarray:
    """Resolve daily return series for a multi-asset weight column.

    Returns an array of shape (len(win_df),) where NaN indicates asset unavailable on that date.
    """
    key = asset_key.lower().strip()
    if key == "ndx":
        return ndx_ret.copy()
    if key == "qqq":
        if "qqq_ret_1d" in win_df.columns:
            arr = pd.to_numeric(win_df["qqq_ret_1d"], errors="coerce").to_numpy(dtype=float)
            arr[0] = 0.0
            return arr
        raise ValueError("Multi-asset column 'qqq' requires 'qqq_ret_1d' in master_df.")
    if key == "gold":
        # Prefer real GLD total return when available, fallback to COMEX gold futures (GC=F) prior to 2004-11
        gld = (
            pd.to_numeric(win_df["gld_ret_1d"], errors="coerce")
            if "gld_ret_1d" in win_df.columns
            else pd.Series(np.nan, index=win_df.index)
        )
        fut = (
            pd.to_numeric(win_df["gold_ret_1d"], errors="coerce")
            if "gold_ret_1d" in win_df.columns
            else (
                pd.to_numeric(win_df["gold"], errors="coerce").pct_change()
                if "gold" in win_df.columns
                else pd.Series(np.nan, index=win_df.index)
            )
        )
        arr = gld.combine_first(fut).to_numpy(dtype=float)
        arr[0] = 0.0
        return arr
    if key == "gld":
        if "gld_ret_1d" in win_df.columns:
            arr = pd.to_numeric(win_df["gld_ret_1d"], errors="coerce").to_numpy(dtype=float)
            arr[0] = 0.0
            return arr
        raise ValueError("Multi-asset column 'gld' requires 'gld_ret_1d' in master_df.")
    if key == "bond":
        if "bond_ret_1d" in win_df.columns:
            arr = pd.to_numeric(win_df["bond_ret_1d"], errors="coerce").to_numpy(dtype=float)
            arr[0] = 0.0
            return arr
        if "vustx_adj_close" in win_df.columns:
            arr = pd.to_numeric(win_df["vustx_adj_close"], errors="coerce").pct_change().to_numpy(dtype=float)
            arr[0] = 0.0
            return arr
        raise ValueError("Multi-asset column 'bond' requires 'bond_ret_1d' or 'vustx_adj_close' in master_df.")
    if key == "sgov":
        if "sgov_ret_1d" in win_df.columns:
            arr = pd.to_numeric(win_df["sgov_ret_1d"], errors="coerce").to_numpy(dtype=float)
            arr[0] = 0.0
            return arr
        if "us3m" in win_df.columns:
            rf_prev = pd.to_numeric(win_df["us3m"], errors="coerce").shift(1).fillna(0.0)
            arr = np.maximum(0.0, rf_prev.to_numpy(dtype=float) / 100.0 - 0.0009) / 252.0
            arr[0] = 0.0
            return arr
        raise ValueError("Multi-asset column 'sgov' requires 'sgov_ret_1d' or 'us3m' in master_df.")
    if key in win_df.columns:
        arr = pd.to_numeric(win_df[key], errors="coerce").to_numpy(dtype=float)
        arr[0] = 0.0
        return arr
    raise ValueError(
        f"Unsupported asset weight column {asset_key!r}. "
        "Supported keys: 'ndx', 'qqq', 'gold', 'gld', 'bond', 'sgov', or a return column in master_df."
    )


def run_backtest_window(
    master_df: pd.DataFrame,
    raw_target_leverage: Union[pd.Series, pd.DataFrame],
    *,
    strategy_name: str,
    years: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    window_label: Optional[str] = None,
    config: Optional[BacktestConfig] = None,
) -> BacktestResult:
    """Run T+1 vectorized backtest on a target window (10y / 20y / 30y / full / custom dates).

    Supports both single-asset ``pd.Series`` (target ^NDX leverage) and multi-asset
    ``pd.DataFrame`` (columns such as ``ndx``, ``gold``, ``bond``, ``sgov``).
    ``raw_target_leverage`` should be computed on the full ``master_df`` so all rolling
    indicators have full warmup before slicing to the target window.
    """
    cfg = config or BacktestConfig()
    if master_df.empty:
        raise ValueError("master_df is empty.")

    is_multi = isinstance(raw_target_leverage, pd.DataFrame)

    if is_multi:
        weights_full = raw_target_leverage.reindex(master_df.index).astype(float)
        weights_full = weights_full.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        weights_full = weights_full.clip(lower=cfg.min_leverage)
        gross_full = weights_full.abs().sum(axis=1)
        scale = np.where(gross_full > cfg.max_leverage, cfg.max_leverage / gross_full, 1.0)
        weights_full = weights_full.mul(scale, axis=0)
    else:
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
        win_sig = weights_full.loc[mask] if is_multi else target_full.loc[mask]
        s_tag = pd.Timestamp(start_date).strftime("%Y%m%d") if start_date else "start"
        e_tag = pd.Timestamp(end_date).strftime("%Y%m%d") if end_date else "end"
        win_label = window_label or f"{s_tag}~{e_tag}"
    elif years is not None:
        start_dt = window_start_date(end_dt, years)
        mask = master_df.index >= start_dt
        win_df = master_df.loc[mask]
        win_sig = weights_full.loc[mask] if is_multi else target_full.loc[mask]
        win_label = window_label or f"{years}y"
    else:
        win_df = master_df
        win_sig = weights_full if is_multi else target_full
        win_label = window_label or "full"

    if len(win_df) < 2:
        raise ValueError(f"Window {win_label} has fewer than 2 trading days.")

    close = win_df["close"].to_numpy(dtype=float)
    n = len(close)

    asset_ret = np.zeros(n, dtype=float)
    asset_ret[1:] = close[1:] / close[:-1] - 1.0

    borrow_rates = _resolve_annual_borrow_rate(win_df, cfg)
    cash_rates = _resolve_annual_cash_rate(win_df, cfg)
    idx = win_df.index

    if is_multi:
        cols = list(win_sig.columns)
        tgt_mat = win_sig.to_numpy(dtype=float)
        applied_mat = np.zeros_like(tgt_mat)
        applied_mat[0, :] = tgt_mat[0, :]
        applied_mat[1:, :] = tgt_mat[:-1, :]  # Strict T+1 execution

        ret_mat = np.column_stack([_resolve_asset_return_array(win_df, c, asset_ret) for c in cols])
        # Zero out applied weight on days where an underlying asset has no valid return yet
        invalid_mask = np.isnan(ret_mat)
        applied_mat = np.where(invalid_mask, 0.0, applied_mat)
        ret_mat = np.where(invalid_mask, 0.0, ret_mat)

        turnover = np.zeros(n, dtype=float)
        turnover[1:] = np.sum(np.abs(applied_mat[1:, :] - applied_mat[:-1, :]), axis=1)

        total_applied = np.sum(applied_mat, axis=1)
        total_tgt = np.sum(tgt_mat, axis=1)
        gross_ret = np.sum(applied_mat * ret_mat, axis=1)

        borrow_cost = np.maximum(0.0, total_applied - 1.0) * (borrow_rates / cfg.trading_days)
        cash_income = np.maximum(0.0, np.minimum(1.0, 1.0 - total_applied)) * (cash_rates / cfg.trading_days)
        trade_cost = turnover * (cfg.cost_bps / 10000.0)

        strat_ret = gross_ret + cash_income - borrow_cost - trade_cost
        strat_ret[0] = 0.0

        equity = np.cumprod(1.0 + strat_ret)
        return BacktestResult(
            strategy_name=strategy_name,
            window_label=win_label,
            start_date=idx[0].strftime("%Y-%m-%d"),
            end_date=idx[-1].strftime("%Y-%m-%d"),
            equity=pd.Series(equity, index=idx, name="equity"),
            applied_leverage=pd.Series(total_applied, index=idx, name="applied_leverage"),
            target_leverage=pd.Series(total_tgt, index=idx, name="target_leverage"),
            strategy_returns=pd.Series(strat_ret, index=idx, name="strategy_return"),
            benchmark_returns=pd.Series(asset_ret, index=idx, name="benchmark_return"),
            daily_turnover=pd.Series(turnover, index=idx, name="turnover"),
            applied_weights=pd.DataFrame(applied_mat, index=idx, columns=cols),
        )

    tgt = win_sig.to_numpy(dtype=float)
    applied = np.zeros(n, dtype=float)
    applied[0] = tgt[0]
    applied[1:] = tgt[:-1]  # Strict T+1 execution

    turnover = np.zeros(n, dtype=float)
    turnover[1:] = np.abs(applied[1:] - applied[:-1])

    borrow_cost = np.maximum(0.0, applied - 1.0) * (borrow_rates / cfg.trading_days)
    cash_income = np.maximum(0.0, np.minimum(1.0, 1.0 - applied)) * (cash_rates / cfg.trading_days)
    trade_cost = turnover * (cfg.cost_bps / 10000.0)

    strat_ret = applied * asset_ret + cash_income - borrow_cost - trade_cost
    strat_ret[0] = 0.0

    equity = np.cumprod(1.0 + strat_ret)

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
