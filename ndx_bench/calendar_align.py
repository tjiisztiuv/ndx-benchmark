"""Trading-calendar alignment engine with strict zero-look-ahead guarantees.

All macro and cross-asset series are aligned onto the ^NDX trading calendar
using publication lags and backward-only ``merge_asof`` (never ``bfill``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SeriesMeta:
    """Metadata describing a macro or cross-asset series."""

    column: str
    source: str
    description: str
    freq: str  # "daily" | "weekly" | "monthly"
    pub_lag_days: int
    max_ffill_days: int


def validate_master_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Validate that master ^NDX dates are normalized, unique, and strictly increasing."""
    idx = pd.to_datetime(dates)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize()
    if len(idx) == 0:
        raise ValueError("Master ^NDX date index is empty.")
    if not idx.is_monotonic_increasing:
        raise ValueError("Master ^NDX date index is not monotonic increasing.")
    if idx.has_duplicates:
        raise ValueError("Master ^NDX date index contains duplicate dates.")
    return idx


def align_series_to_calendar(
    series_df: pd.DataFrame,
    master_dates: pd.DatetimeIndex,
    *,
    pub_lag_days: int = 0,
    max_ffill_days: Optional[int] = None,
    date_col: str = "date",
    value_col: str = "value",
) -> pd.Series:
    """Align an observation series onto ``master_dates`` without look-ahead bias.

    Steps:
    1. Parse observation dates (tz-naive normalized) and drop non-finite values.
    2. Shift each observation date forward by ``pub_lag_days`` to obtain its
       ``available_date`` (the earliest calendar date the data was public).
    3. Use ``pd.merge_asof(..., direction="backward")`` so each ^NDX trading day
       receives the most recent observation with ``available_date <= trading_date``
       within ``max_ffill_days`` tolerance.
    """
    master_idx = validate_master_dates(master_dates)
    if series_df is None or series_df.empty:
        return pd.Series(np.nan, index=master_idx, dtype=float)

    src = series_df[[date_col, value_col]].copy()
    src[date_col] = pd.to_datetime(src[date_col], errors="coerce")
    if src[date_col].dt.tz is not None:
        src[date_col] = src[date_col].dt.tz_localize(None)
    src[date_col] = src[date_col].dt.normalize()
    src[value_col] = pd.to_numeric(src[value_col], errors="coerce")
    src = src.dropna(subset=[date_col, value_col])

    if src.empty:
        return pd.Series(np.nan, index=master_idx, dtype=float)

    if pub_lag_days < 0:
        raise ValueError("pub_lag_days must be >= 0 to avoid look-ahead bias.")

    src["available_date"] = src[date_col] + pd.to_timedelta(pub_lag_days, unit="D")
    src = src.sort_values(["available_date", date_col]).drop_duplicates(
        subset=["available_date"], keep="last"
    )

    left = pd.DataFrame({"date": master_idx})
    right = src[["available_date", value_col]].reset_index(drop=True)

    tolerance = pd.Timedelta(days=max_ffill_days) if max_ffill_days is not None else None
    merged = pd.merge_asof(
        left,
        right,
        left_on="date",
        right_on="available_date",
        direction="backward",
        tolerance=tolerance,
    )
    out = pd.Series(merged[value_col].to_numpy(dtype=float), index=master_idx)
    return out


def window_start_date(end_date: pd.Timestamp, years: int) -> pd.Timestamp:
    """Compute exact N-year lookback start date anchored at ``end_date``."""
    return pd.Timestamp(end_date) - pd.DateOffset(years=years)


def audit_alignment(
    df: pd.DataFrame,
    columns: Iterable[str],
    windows: tuple[int, ...] = (10, 20, 30),
) -> Dict[str, dict]:
    """Compute per-column non-null coverage across 10y/20y/30y/full windows."""
    if df.empty:
        return {}
    end_dt = df.index.max()
    audit: Dict[str, dict] = {}
    for col in columns:
        if col not in df.columns:
            continue
        s = df[col]
        valid = s.dropna()
        entry = {
            "first_valid_date": valid.index.min().strftime("%Y-%m-%d") if not valid.empty else None,
            "last_valid_date": valid.index.max().strftime("%Y-%m-%d") if not valid.empty else None,
            "full_coverage_pct": round(float(s.notna().mean() * 100.0), 2),
        }
        for yr in windows:
            start_dt = window_start_date(end_dt, yr)
            sub = s.loc[s.index >= start_dt]
            cov = float(sub.notna().mean() * 100.0) if len(sub) > 0 else 0.0
            entry[f"cov_{yr}y_pct"] = round(cov, 2)
        audit[col] = entry
    return audit
