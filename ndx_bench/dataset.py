"""Master dataset builder: combines ^NDX full OHLCV + derived features + calendar-aligned macro signals."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ndx_bench.calendar_align import (
    align_series_to_calendar,
    audit_alignment,
    validate_master_dates,
)
from ndx_bench.sources import (
    FRED_SPECS,
    YAHOO_SPECS,
    load_or_fetch_fred,
    load_or_fetch_ndx,
    load_or_fetch_yahoo,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(ROOT_DIR, "data")


def _compute_rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def _rolling_pct_rank(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Causal rolling percentile rank (0..100) using only observations up to t."""
    arr = series.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan, dtype=float)
    for i in range(len(arr)):
        val = arr[i]
        if np.isnan(val):
            continue
        start = max(0, i - window + 1)
        win = arr[start : i + 1]
        valid = win[~np.isnan(win)]
        if len(valid) < min_periods:
            continue
        out[i] = float((valid <= val).mean() * 100.0)
    return pd.Series(out, index=series.index)


def compute_ndx_features(ndx_df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical, momentum, volatility, and valuation-proxy features on full ^NDX history."""
    df = ndx_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").set_index("date")
    validate_master_dates(df.index)

    out = pd.DataFrame(index=df.index)
    out.index.name = "date"
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(df[col], errors="coerce")
    out["ndx_source"] = df["source"].astype(str) if "source" in df.columns else "unknown"

    c = out["close"]
    out["ret_1d"] = c.pct_change()
    out["log_ret_1d"] = np.log(c / c.shift(1))

    # Moving averages & trend
    for w in (20, 50, 100, 200, 250):
        out[f"sma_{w}"] = c.rolling(w, min_periods=w).mean()

    out["ema_12"] = c.ewm(span=12, adjust=False).mean()
    out["ema_26"] = c.ewm(span=26, adjust=False).mean()
    out["sma200_slope_20d"] = (out["sma_200"] / out["sma_200"].shift(20) - 1.0) * 100.0

    sma_valid = out["sma_20"].notna() & out["sma_50"].notna() & out["sma_200"].notna()
    score = (
        (c > out["sma_20"]).astype(int)
        + (c > out["sma_50"]).astype(int)
        + (c > out["sma_200"]).astype(int)
        + (out["sma_20"] > out["sma_50"]).astype(int)
        + (out["sma_50"] > out["sma_200"]).astype(int)
    ).astype(float)
    score[~sma_valid] = np.nan
    out["sma_score"] = score

    # Momentum & oscillators
    out["rsi_7"] = _compute_rsi(c, 7)
    out["rsi_14"] = _compute_rsi(c, 14)
    out["macd"] = out["ema_12"] - out["ema_26"]
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    for w in (20, 60, 120, 252):
        out[f"roc_{w}"] = (c / c.shift(w) - 1.0) * 100.0

    # Drawdown & causal valuation proxies
    out["ath"] = c.cummax()
    out["drawdown"] = c / out["ath"] - 1.0
    out["high_252d"] = c.rolling(252, min_periods=1).max()
    out["low_252d"] = c.rolling(252, min_periods=1).min()
    out["from_high_1y_pct"] = (c / out["high_252d"] - 1.0) * 100.0
    out["from_low_1y_pct"] = (c / out["low_252d"] - 1.0) * 100.0
    out["ma250_dev_pct"] = (c / out["sma_250"] - 1.0) * 100.0
    out["pct_rank_10y"] = _rolling_pct_rank(out["ma250_dev_pct"], window=2520, min_periods=252)

    # Realized volatility (annualized %)
    for w in (10, 20, 30, 60, 252):
        out[f"rvol_{w}"] = out["ret_1d"].rolling(w, min_periods=w).std() * np.sqrt(252.0) * 100.0
    out["rvol_30_pct_rank_10y"] = _rolling_pct_rank(out["rvol_30"], window=2520, min_periods=252)

    return out


def _transform_monthly_yoy(df: pd.DataFrame, periods: int = 12) -> pd.DataFrame:
    s = df.sort_values("date").copy()
    s["value"] = (s["value"] / s["value"].shift(periods) - 1.0) * 100.0
    return s.dropna(subset=["value"])


def _transform_sahm(df: pd.DataFrame) -> pd.DataFrame:
    """Real-time Sahm-like indicator: UNRATE minus trailing 12-month min UNRATE."""
    s = df.sort_values("date").copy()
    s["value"] = s["value"] - s["value"].rolling(12, min_periods=12).min()
    return s.dropna(subset=["value"])


def _transform_rolling_mean(df: pd.DataFrame, window: int) -> pd.DataFrame:
    s = df.sort_values("date").copy()
    s["value"] = s["value"].rolling(window, min_periods=window).mean()
    return s.dropna(subset=["value"])


def build_master_dataset(
    data_dir: str = DEFAULT_DATA_DIR,
    *,
    force: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch/load ^NDX and all macro/cross-asset series, align strictly, and save master dataset."""
    raw_dir = os.path.join(data_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    ndx_raw, reconcile_stats = load_or_fetch_ndx(raw_dir, force=force)
    master = compute_ndx_features(ndx_raw)
    master_dates = master.index

    # Fetch Yahoo & FRED series in parallel
    yahoo_data: Dict[str, pd.DataFrame] = {}
    fred_data: Dict[str, pd.DataFrame] = {}
    fetch_errors: Dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {}
        for key, spec in YAHOO_SPECS.items():
            futures[pool.submit(load_or_fetch_yahoo, spec, raw_dir, force=force)] = ("yahoo", key)
        for key, spec in FRED_SPECS.items():
            futures[pool.submit(load_or_fetch_fred, spec, raw_dir, force=force)] = ("fred", key)

        for fut in as_completed(futures):
            kind, key = futures[fut]
            try:
                res = fut.result()
                if kind == "yahoo":
                    yahoo_data[key] = res
                else:
                    fred_data[key] = res
            except Exception as exc:  # noqa: BLE001
                fetch_errors[f"{kind}:{key}"] = f"{type(exc).__name__}: {exc}"

    aligned_cols: list[str] = []

    # 1. Align Yahoo cross-asset & volatility series (lag=0, market daily)
    def _align_yf(key: str, out_col: str) -> None:
        if key not in yahoo_data:
            master[out_col] = np.nan
            return
        spec = YAHOO_SPECS[key]
        master[out_col] = align_series_to_calendar(
            yahoo_data[key],
            master_dates,
            pub_lag_days=0,
            max_ffill_days=spec.max_ffill_days,
        )
        aligned_cols.append(out_col)

    _align_yf("spx", "spx_close")
    _align_yf("qqq", "qqq_adj_close")
    _align_yf("gld", "gld_adj_close")
    _align_yf("vustx", "vustx_adj_close")
    _align_yf("sgov", "sgov_adj_close")
    _align_yf("vix", "vix")
    _align_yf("vxn", "vxn")
    _align_yf("vix3m", "vix3m")
    _align_yf("dxy", "dxy")
    _align_yf("gold", "gold")
    _align_yf("wti_oil", "wti_oil")

    # Derived cross-asset & volatility signals (strictly causal on aligned series)
    master["ndx_spx_ratio"] = master["close"] / master["spx_close"]
    master["ndx_spx_roc60"] = (master["ndx_spx_ratio"] / master["ndx_spx_ratio"].shift(60) - 1.0) * 100.0
    master["qqq_ret_1d"] = master["qqq_adj_close"].pct_change()
    master["gold_ret_1d"] = master["gold"].pct_change()
    master["gld_ret_1d"] = master["gld_adj_close"].pct_change()
    master["bond_ret_1d"] = master["vustx_adj_close"].pct_change()
    master["dxy_roc60"] = (master["dxy"] / master["dxy"].shift(60) - 1.0) * 100.0

    master["vix_sma20"] = master["vix"].rolling(20, min_periods=20).mean()
    master["vix_5d_chg"] = master["vix"] - master["vix"].shift(5)
    master["vega_guard_ratio"] = master["vix"] / master["vix_sma20"]
    master["vix_pct_rank_5y"] = _rolling_pct_rank(master["vix"], window=1260, min_periods=252)
    master["vix_term_ratio"] = master["vix"] / master["vix3m"]
    aligned_cols.extend(
        [
            "ndx_spx_ratio",
            "ndx_spx_roc60",
            "qqq_ret_1d",
            "gold_ret_1d",
            "gld_ret_1d",
            "bond_ret_1d",
            "dxy_roc60",
            "vix_sma20",
            "vix_5d_chg",
            "vega_guard_ratio",
            "vix_pct_rank_5y",
            "vix_term_ratio",
        ]
    )

    # 2. Align FRED series with strict publication lags
    def _align_fred(key: str, out_col: str, transform=None) -> None:
        if key not in fred_data:
            master[out_col] = np.nan
            return
        spec = FRED_SPECS[key]
        src_df = transform(fred_data[key]) if transform is not None else fred_data[key]
        master[out_col] = align_series_to_calendar(
            src_df,
            master_dates,
            pub_lag_days=spec.pub_lag_days,
            max_ffill_days=spec.max_ffill_days,
        )
        aligned_cols.append(out_col)

    for k in ("us10y", "us2y", "us3m", "spread_10y2y", "fed_funds", "real_rate_10y", "breakeven_10y"):
        _align_fred(k, k)
    master["spread_10y3m"] = master["us10y"] - master["us3m"]
    aligned_cols.append("spread_10y3m")

    for k in ("stlfsi", "nfci", "baa10y_spread", "unrate"):
        _align_fred(k, k)

    _align_fred("icsa", "icsa_4w_ma", transform=lambda d: _transform_rolling_mean(d, 4))
    _align_fred("walcl", "walcl_yoy", transform=lambda d: _transform_monthly_yoy(d, 52))
    _align_fred("cpi_index", "cpi_yoy", transform=lambda d: _transform_monthly_yoy(d, 12))
    _align_fred("unrate", "sahm_diff", transform=_transform_sahm)
    _align_fred("m2_stock", "m2_yoy", transform=lambda d: _transform_monthly_yoy(d, 12))

    # 30y-compatible real rate proxy (10Y nominal minus lagged CPI YoY)
    master["real_rate_proxy"] = master["us10y"] - master["cpi_yoy"]
    # SGOV total-return daily series: real SGOV Adj Close post-2020-05, spliced with DTB3 (-9bp ER) prior
    sgov_real_ret = master["sgov_adj_close"].pct_change()
    tbill_proxy_ret = (master["us3m"].shift(1) / 100.0 - 0.0009).clip(lower=0.0) / 252.0
    master["sgov_ret_1d"] = sgov_real_ret.combine_first(tbill_proxy_ret)
    aligned_cols.extend(["real_rate_proxy", "sgov_ret_1d"])

    # Save master CSV + metadata
    master_path = os.path.join(data_dir, "ndx_master.csv")
    master.to_csv(master_path, index_label="date")

    coverage = audit_alignment(master, list(dict.fromkeys(aligned_cols)))
    meta: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "rows": int(len(master)),
        "start_date": master.index.min().strftime("%Y-%m-%d"),
        "end_date": master.index.max().strftime("%Y-%m-%d"),
        "columns": list(master.columns),
        "ndx_reconcile": reconcile_stats,
        "fetch_errors": fetch_errors,
        "macro_coverage": coverage,
    }
    meta_path = os.path.join(data_dir, "dataset_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return master, meta


def load_master_dataset(data_dir: str = DEFAULT_DATA_DIR) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load pre-built ``ndx_master.csv`` and ``dataset_meta.json``."""
    master_path = os.path.join(data_dir, "ndx_master.csv")
    meta_path = os.path.join(data_dir, "dataset_meta.json")
    if not os.path.exists(master_path):
        raise FileNotFoundError(
            f"Master dataset not found at {master_path}. Run `ndx-bench sync` first."
        )
    df = pd.read_csv(master_path, parse_dates=["date"], index_col="date")
    validate_master_dates(df.index)
    meta: Dict[str, Any] = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return df, meta
