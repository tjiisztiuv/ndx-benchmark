"""Data acquisition and caching layer for Nasdaq-100 (^NDX), cross-assets, and FRED macro series.

Design principles:
- Primary historical market data via Yahoo Finance v8 chart API (supports full ^NDX since 1985-10-01)
  with automatic ``curl -4`` fallback if Python TLS encounters proxy/LibreSSL issues.
- Dual-source cross-validation for ^NDX recent window using akshare Sina US index (``.NDX``).
- Macro series via FRED public ``fredgraph.csv`` endpoint with ``curl -4`` fallback.
- Local CSV caching under ``data/raw/`` with freshness checks (<= 1 day reuse unless ``force=True``).
"""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

USER_AGENT = "Mozilla/5.0 (ndx-benchmark/0.1)"
NDX_START = "1985-10-01"
DEFAULT_START = "1985-01-01"

# Relative divergence thresholds between Yahoo and akshare for ^NDX Close
DISPUTE_WARN_PCT = 0.0005  # 5 bps
DISPUTE_FAIL_PCT = 0.005   # 0.5%


@dataclass(frozen=True)
class YahooSpec:
    key: str
    symbol: str
    description: str
    use_adj_close: bool = False
    max_ffill_days: int = 10


@dataclass(frozen=True)
class FredSpec:
    key: str
    series_id: str
    description: str
    freq: str  # "daily" | "weekly" | "monthly"
    pub_lag_days: int
    max_ffill_days: int


YAHOO_SPECS: Dict[str, YahooSpec] = {
    "spx": YahooSpec("spx", "^GSPC", "S&P 500 Index", max_ffill_days=10),
    "qqq": YahooSpec("qqq", "QQQ", "Invesco QQQ Trust ETF (Adj Close)", use_adj_close=True, max_ffill_days=10),
    "gld": YahooSpec("gld", "GLD", "SPDR Gold Shares ETF (Adj Close)", use_adj_close=True, max_ffill_days=10),
    "vustx": YahooSpec("vustx", "VUSTX", "Vanguard Long-Term Treasury Fund (Adj Close)", use_adj_close=True, max_ffill_days=10),
    "sgov": YahooSpec("sgov", "SGOV", "iShares 0-3 Month Treasury Bond ETF (Adj Close)", use_adj_close=True, max_ffill_days=10),
    "vix": YahooSpec("vix", "^VIX", "CBOE Volatility Index (VIX)", max_ffill_days=10),
    "vxn": YahooSpec("vxn", "^VXN", "CBOE Nasdaq-100 Volatility Index (VXN)", max_ffill_days=10),
    "vix3m": YahooSpec("vix3m", "^VIX3M", "CBOE 3-Month Volatility Index (VIX3M)", max_ffill_days=10),
    "dxy": YahooSpec("dxy", "DX-Y.NYB", "US Dollar Index (DXY)", max_ffill_days=10),
    "gold": YahooSpec("gold", "GC=F", "COMEX Gold Futures", max_ffill_days=10),
    "wti_oil": YahooSpec("wti_oil", "CL=F", "WTI Crude Oil Futures", max_ffill_days=10),
}

FRED_SPECS: Dict[str, FredSpec] = {
    "us10y": FredSpec("us10y", "DGS10", "10Y US Treasury Yield (%)", "daily", pub_lag_days=0, max_ffill_days=10),
    "us2y": FredSpec("us2y", "DGS2", "2Y US Treasury Yield (%)", "daily", pub_lag_days=0, max_ffill_days=10),
    "us3m": FredSpec("us3m", "DTB3", "3M US Treasury Bill Rate (%)", "daily", pub_lag_days=0, max_ffill_days=10),
    "spread_10y2y": FredSpec("spread_10y2y", "T10Y2Y", "10Y-2Y Treasury Spread (%)", "daily", pub_lag_days=0, max_ffill_days=10),
    "fed_funds": FredSpec("fed_funds", "DFF", "Effective Federal Funds Rate (%)", "daily", pub_lag_days=1, max_ffill_days=10),
    "real_rate_10y": FredSpec("real_rate_10y", "DFII10", "10Y TIPS Real Yield (%)", "daily", pub_lag_days=0, max_ffill_days=10),
    "breakeven_10y": FredSpec("breakeven_10y", "T10YIE", "10Y Breakeven Inflation (%)", "daily", pub_lag_days=0, max_ffill_days=10),
    "stlfsi": FredSpec("stlfsi", "STLFSI4", "St. Louis Fed Financial Stress Index", "weekly", pub_lag_days=5, max_ffill_days=18),
    "nfci": FredSpec("nfci", "NFCI", "Chicago Fed National Financial Conditions Index", "weekly", pub_lag_days=5, max_ffill_days=18),
    "icsa": FredSpec("icsa", "ICSA", "Initial Jobless Claims", "weekly", pub_lag_days=5, max_ffill_days=18),
    "walcl": FredSpec("walcl", "WALCL", "Federal Reserve Total Assets (M USD)", "weekly", pub_lag_days=1, max_ffill_days=18),
    "baa10y_spread": FredSpec("baa10y_spread", "BAA10YM", "Moody's Baa Corp - 10Y Treasury Spread (%)", "monthly", pub_lag_days=35, max_ffill_days=70),
    "cpi_index": FredSpec("cpi_index", "CPIAUCSL", "US CPI All Urban Consumers Index", "monthly", pub_lag_days=45, max_ffill_days=70),
    "unrate": FredSpec("unrate", "UNRATE", "US Unemployment Rate (%)", "monthly", pub_lag_days=38, max_ffill_days=70),
    "m2_stock": FredSpec("m2_stock", "M2SL", "US M2 Money Stock (B USD)", "monthly", pub_lag_days=55, max_ffill_days=70),
}


def _http_get_text(url: str, timeout: int = 15) -> str:
    """GET text via requests with automatic ``curl -4`` fallback."""
    req_err: Optional[str] = None
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        if resp.status_code == 200 and resp.text.strip():
            return resp.text
        req_err = f"HTTP {resp.status_code}"
    except Exception as exc:  # noqa: BLE001
        req_err = f"{type(exc).__name__}: {exc}"

    proc = subprocess.run(
        ["curl", "-sS", "-4", "-m", str(max(timeout, 20)), "-f", "-A", USER_AGENT, url],
        capture_output=True,
        text=True,
        timeout=max(timeout, 20) + 5,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout
    curl_err = (proc.stderr or "").strip() or f"curl exit {proc.returncode}"
    raise RuntimeError(f"GET failed for {url}: requests=({req_err}); curl=({curl_err})")


def _is_cache_fresh(path: str, max_age_days: int = 1) -> bool:
    if not os.path.exists(path):
        return False
    mtime = datetime.fromtimestamp(os.path.getmtime(path)).date()
    return (datetime.now().date() - mtime).days <= max_age_days


def parse_yahoo_chart_json(raw_text: str, *, use_adj_close: bool = False) -> pd.DataFrame:
    """Parse Yahoo Finance v8 chart JSON into daily OHLCV DataFrame indexed by NY date."""
    payload = json.loads(raw_text)
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise RuntimeError(f"Yahoo chart API error: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise RuntimeError("Yahoo chart API returned empty result.")

    res = results[0]
    timestamps = res.get("timestamp") or []
    indicators = res.get("indicators") or {}
    quote_list = indicators.get("quote") or [{}]
    q = quote_list[0]

    if not timestamps:
        raise RuntimeError("Yahoo chart API returned zero timestamps.")

    dates = (
        pd.to_datetime(timestamps, unit="s", utc=True)
        .tz_convert("America/New_York")
        .normalize()
        .tz_localize(None)
    )

    close_arr = q.get("close")
    if use_adj_close:
        adj_list = indicators.get("adjclose") or []
        if adj_list and adj_list[0].get("adjclose") is not None:
            close_arr = adj_list[0]["adjclose"]

    df = pd.DataFrame(
        {
            "date": dates,
            "open": pd.to_numeric(q.get("open"), errors="coerce"),
            "high": pd.to_numeric(q.get("high"), errors="coerce"),
            "low": pd.to_numeric(q.get("low"), errors="coerce"),
            "close": pd.to_numeric(close_arr, errors="coerce"),
            "volume": pd.to_numeric(q.get("volume"), errors="coerce"),
        }
    )
    df = df.dropna(subset=["date", "close"])
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return df


def fetch_yahoo_ohlcv(
    symbol: str,
    *,
    start: str = DEFAULT_START,
    end: Optional[str] = None,
    use_adj_close: bool = False,
) -> pd.DataFrame:
    """Fetch full daily OHLCV from Yahoo Finance v8 chart API."""
    start_ts = int(datetime.strptime(start, "%Y-%m-%d").timestamp())
    end_dt = datetime.strptime(end, "%Y-%m-%d") + timedelta(days=2) if end else datetime.now() + timedelta(days=2)
    end_ts = int(end_dt.timestamp())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}"
        f"?period1={start_ts}&period2={end_ts}&interval=1d&events=div,splits"
    )
    raw_text = _http_get_text(url, timeout=20)
    return parse_yahoo_chart_json(raw_text, use_adj_close=use_adj_close)


def fetch_akshare_ndx_recent(lookback_days: int = 60) -> Optional[pd.DataFrame]:
    """Fetch recent .NDX daily bars from akshare Sina US index API for cross-validation."""
    try:
        import akshare as ak
    except ImportError:
        return None

    try:
        raw = ak.index_us_stock_sina(symbol=".NDX")
        if raw is None or raw.empty:
            return None
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(raw["date"], errors="coerce").dt.normalize(),
                "open": pd.to_numeric(raw["open"], errors="coerce"),
                "high": pd.to_numeric(raw["high"], errors="coerce"),
                "low": pd.to_numeric(raw["low"], errors="coerce"),
                "close": pd.to_numeric(raw["close"], errors="coerce"),
                "volume": pd.to_numeric(raw["volume"], errors="coerce"),
            }
        )
        df = df.dropna(subset=["date", "close"]).sort_values("date")
        cutoff = pd.Timestamp(date.today() - timedelta(days=lookback_days))
        return df[df["date"] >= cutoff].reset_index(drop=True)
    except Exception:  # noqa: BLE001
        return None


def reconcile_ndx_sources(
    yahoo_df: pd.DataFrame,
    ak_df: Optional[pd.DataFrame],
) -> Tuple[pd.DataFrame, dict]:
    """Cross-validate Yahoo ^NDX against akshare .NDX on overlapping recent dates.

    - Patches dates present in akshare but missing/NaN in Yahoo.
    - Tracks per-row ``source`` (``yahoo_chart`` or ``akshare_sina``).
    - Flags any completed bar with >0.5% relative Close divergence.
    """
    yf = yahoo_df.copy()
    yf["source"] = "yahoo_chart"
    yf = yf.set_index("date").sort_index()

    stats = {
        "matched_days": 0,
        "max_diff_bp": 0.0,
        "patched_dates": [],
        "disputed_dates": [],
        "akshare_available": ak_df is not None and not ak_df.empty,
    }

    if ak_df is None or ak_df.empty:
        return yf.reset_index(), stats

    ak = ak_df.copy().set_index("date").sort_index()
    overlap = yf.index.intersection(ak.index)
    for dt in overlap:
        c_yf = float(yf.loc[dt, "close"])
        c_ak = float(ak.loc[dt, "close"])
        if c_yf <= 0 or c_ak <= 0:
            continue
        diff_pct = abs(c_yf - c_ak) / c_yf
        diff_bp = diff_pct * 10000.0
        stats["matched_days"] += 1
        stats["max_diff_bp"] = max(stats["max_diff_bp"], round(diff_bp, 3))
        if diff_pct > DISPUTE_FAIL_PCT:
            stats["disputed_dates"].append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "yahoo_close": c_yf,
                    "akshare_close": c_ak,
                    "diff_pct": round(diff_pct * 100.0, 4),
                }
            )

    # Patch missing dates inside akshare's window (exclude future/unclosed today if needed)
    min_ak = ak.index.min()
    missing = ak.index.difference(yf.index)
    for dt in missing:
        if dt >= min_ak:
            row = ak.loc[dt].copy()
            row["source"] = "akshare_sina"
            yf.loc[dt] = row
            stats["patched_dates"].append(dt.strftime("%Y-%m-%d"))

    yf = yf.sort_index()
    return yf.reset_index(), stats


def parse_fred_csv(csv_text: str, *, max_date: Optional[str] = None) -> pd.DataFrame:
    """Parse FRED fredgraph.csv text into DataFrame[date, value]."""
    reader = csv.reader(io.StringIO(csv_text.strip()))
    header = next(reader, None)
    if not header or len(header) < 2:
        raise RuntimeError("FRED CSV header invalid.")

    cutoff = max_date or date.today().isoformat()
    rows: List[Tuple[str, float]] = []
    for row in reader:
        if len(row) < 2:
            continue
        dt_str = row[0].strip()
        raw_val = row[1].strip()
        if not dt_str or raw_val in ("", ".", "NA", "NaN"):
            continue
        if dt_str > cutoff:
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if np.isnan(val):
            continue
        rows.append((dt_str, val))

    if not rows:
        raise RuntimeError("FRED CSV yielded zero valid rows.")
    df = pd.DataFrame(rows, columns=["date", "value"])
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)


def fetch_fred_series(series_id: str, *, start: str = "1980-01-01") -> pd.DataFrame:
    """Fetch a FRED series via public fredgraph.csv endpoint."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}"
    csv_text = _http_get_text(url, timeout=20)
    return parse_fred_csv(csv_text)


def load_or_fetch_ndx(raw_dir: str, *, force: bool = False) -> Tuple[pd.DataFrame, dict]:
    """Load cached ^NDX OHLCV or fetch + cross-validate with akshare."""
    os.makedirs(raw_dir, exist_ok=True)
    cache_path = os.path.join(raw_dir, "ndx_ohlcv.csv")
    meta_path = os.path.join(raw_dir, "ndx_reconcile.json")

    if not force and _is_cache_fresh(cache_path):
        df = pd.read_csv(cache_path, parse_dates=["date"])
        stats = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                stats = json.load(f)
        stats["from_cache"] = True
        return df, stats

    yf_df = fetch_yahoo_ohlcv("^NDX", start=NDX_START)
    ak_df = fetch_akshare_ndx_recent(lookback_days=60)
    merged, stats = reconcile_ndx_sources(yf_df, ak_df)
    stats["from_cache"] = False
    merged.to_csv(cache_path, index=False)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return merged, stats


def load_or_fetch_yahoo(spec: YahooSpec, raw_dir: str, *, force: bool = False) -> pd.DataFrame:
    """Load cached Yahoo series or fetch fresh."""
    os.makedirs(raw_dir, exist_ok=True)
    cache_path = os.path.join(raw_dir, f"yahoo_{spec.key}.csv")
    if not force and _is_cache_fresh(cache_path):
        return pd.read_csv(cache_path, parse_dates=["date"])

    df = fetch_yahoo_ohlcv(spec.symbol, start=DEFAULT_START, use_adj_close=spec.use_adj_close)
    out = df[["date", "close"]].rename(columns={"close": "value"})
    out.to_csv(cache_path, index=False)
    return out


def load_or_fetch_fred(spec: FredSpec, raw_dir: str, *, force: bool = False) -> pd.DataFrame:
    """Load cached FRED series or fetch fresh."""
    os.makedirs(raw_dir, exist_ok=True)
    cache_path = os.path.join(raw_dir, f"fred_{spec.key}.csv")
    if not force and _is_cache_fresh(cache_path):
        return pd.read_csv(cache_path, parse_dates=["date"])

    df = fetch_fred_series(spec.series_id, start="1980-01-01")
    df.to_csv(cache_path, index=False)
    return df
