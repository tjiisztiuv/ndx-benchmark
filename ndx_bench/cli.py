"""Command-line interface for ndx-benchmark."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from ndx_bench.dataset import DEFAULT_DATA_DIR, ROOT_DIR, build_master_dataset, load_master_dataset
from ndx_bench.engine import BacktestConfig, BacktestResult, run_backtest_window
from ndx_bench.metrics import summarize_result
from ndx_bench.report import generate_evaluation_report
from ndx_bench.strategies import get_baselines
from ndx_bench.strategy_api import (
    LoadedStrategy,
    check_lookahead_bias,
    load_strategy_from_file,
    validate_strategy_columns,
)

DEFAULT_REPORTS_DIR = os.path.join(ROOT_DIR, "reports")


@dataclass(frozen=True)
class WindowSpec:
    label: str
    years: Optional[int] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None


def _parse_windows(raw: str) -> List[WindowSpec]:
    out: List[WindowSpec] = []
    for tok in raw.split(","):
        t = tok.strip()
        if not t:
            continue
        low = t.lower()
        if low == "full":
            out.append(WindowSpec("full"))
        elif low.endswith("y") and low[:-1].isdigit():
            yr = int(low[:-1])
            out.append(WindowSpec(f"{yr}y", years=yr))
        elif "~" in t or ":" in t:
            sep = "~" if "~" in t else ":"
            parts = [p.strip() for p in t.split(sep, 1)]
            if len(parts) != 2 or (not parts[0] and not parts[1]):
                raise ValueError(f"Invalid date range window: {tok!r}")
            s_iso = pd.Timestamp(parts[0]).strftime("%Y-%m-%d") if parts[0] else None
            e_iso = pd.Timestamp(parts[1]).strftime("%Y-%m-%d") if parts[1] else None
            s_tag = pd.Timestamp(s_iso).strftime("%Y%m%d") if s_iso else "start"
            e_tag = pd.Timestamp(e_iso).strftime("%Y%m%d") if e_iso else "end"
            out.append(WindowSpec(f"{s_tag}~{e_tag}", start_date=s_iso, end_date=e_iso))
        else:
            raise ValueError(
                f"Invalid window specification: {tok!r} (expected e.g. 10y,20y,30y,20250101~20261130,full)"
            )
    return out


def cmd_sync(args: argparse.Namespace) -> int:
    master, meta = build_master_dataset(data_dir=args.data_dir, force=args.force)
    print(
        f"[sync] Master dataset ready: {meta['rows']} rows "
        f"({meta['start_date']} -> {meta['end_date']}), {len(meta['columns'])} columns."
    )
    rec = meta.get("ndx_reconcile", {})
    if rec:
        print(
            f"[sync] ^NDX reconcile: akshare={rec.get('akshare_available')}, "
            f"matched={rec.get('matched_days')}, max_diff={rec.get('max_diff_bp')}bp, "
            f"patched={len(rec.get('patched_dates', []))}, disputed={len(rec.get('disputed_dates', []))}"
        )
    if meta.get("fetch_errors"):
        print(f"[sync] Warnings (partial fetch errors): {meta['fetch_errors']}", file=sys.stderr)
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    df, meta = load_master_dataset(data_dir=args.data_dir)
    print(f"Rows: {len(df)} | Date range: {df.index.min().date()} -> {df.index.max().date()}")
    print(f"Columns ({len(df.columns)}):")
    for col in df.columns:
        valid = df[col].dropna()
        first_dt = valid.index.min().strftime("%Y-%m-%d") if not valid.empty else "NONE"
        print(f"  - {col:24s} | first_valid={first_dt} | non_null={len(valid)}/{len(df)}")
    if args.json:
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    if args.sync:
        build_master_dataset(data_dir=args.data_dir, force=args.force)

    master_df, meta = load_master_dataset(data_dir=args.data_dir)
    windows = _parse_windows(args.windows)

    user_strategies: List[LoadedStrategy] = []
    for spath in args.strategy or []:
        strat = load_strategy_from_file(spath)
        missing = validate_strategy_columns(strat, master_df)
        if missing:
            raise ValueError(f"Strategy {strat.name} requires missing columns: {missing}")
        user_strategies.append(strat)

    baselines: List[LoadedStrategy] = []
    if args.baselines.lower() != "none":
        bl_names = [x.strip() for x in args.baselines.split(",") if x.strip()]
        baselines = get_baselines(bl_names)

    all_strategies = user_strategies + baselines
    if not all_strategies:
        raise ValueError("No strategies selected. Provide --strategy or --baselines.")

    highlight_names = {s.name for s in user_strategies}

    # Check look-ahead bias for user strategies (and optionally baselines)
    lookahead_checks: Dict[str, str] = {}
    signals_by_name: Dict[str, object] = {}
    for s in all_strategies:
        sig = s.fn(master_df)
        signals_by_name[s.name] = sig
        if s.name in highlight_names and not args.skip_lookahead_check:
            ok, msg = check_lookahead_bias(s.fn, master_df)
            lookahead_checks[s.name] = msg
            if not ok:
                print(f"[WARN] Look-ahead check failed for {s.name}: {msg}", file=sys.stderr)

    cfg = BacktestConfig(
        min_leverage=args.min_leverage,
        max_leverage=args.max_leverage,
        rate_mode=args.rate_mode,
        financing_rate=args.financing_rate,
        borrow_spread=args.borrow_spread,
        cash_yield=args.cash_yield,
        cost_bps=args.cost_bps,
    )

    summaries_by_window: Dict[str, List[dict]] = {}
    results_by_window: Dict[str, List[BacktestResult]] = {}
    rf_series = master_df["us3m"] if "us3m" in master_df.columns else None

    for w in windows:
        w_results: List[BacktestResult] = []
        w_summaries: List[dict] = []
        for s in all_strategies:
            res = run_backtest_window(
                master_df,
                signals_by_name[s.name],
                strategy_name=s.name,
                years=w.years,
                start_date=w.start_date,
                end_date=w.end_date,
                window_label=w.label,
                config=cfg,
            )
            w_results.append(res)
            w_summaries.append(summarize_result(res, rf_series=rf_series, trading_days=cfg.trading_days))
        results_by_window[w.label] = w_results
        summaries_by_window[w.label] = w_summaries

    run_name = args.name or (
        "_".join(s.name for s in user_strategies) if user_strategies else f"baselines_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    out_dir = os.path.join(args.reports_dir, run_name)
    report_path = generate_evaluation_report(
        out_dir,
        window_order=[w.label for w in windows],
        summaries_by_window=summaries_by_window,
        results_by_window=results_by_window,
        highlight_names=highlight_names,
        lookahead_checks=lookahead_checks,
        config=cfg,
        meta=meta,
    )

    # Print concise terminal summary
    for w in windows:
        print(f"\n=== {w.label.upper()} ===")
        for r in summaries_by_window[w.label]:
            tag = "*" if r["strategy"] in highlight_names else " "
            print(
                f"{tag} {r['strategy']:24s} | NAV={r['final_nav']:7.2f}x | "
                f"CAGR={r['cagr']*100:+6.2f}% | MaxDD={r['max_dd']*100:+6.2f}% | "
                f"Sharpe={r['sharpe_2pct']:5.2f} | AvgLev={r['avg_leverage']:.2f}x"
            )
    print(f"\nReport written to: {report_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ndx-bench", description="Nasdaq-100 (^NDX) 10y/20y/30y strategy benchmark")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Directory for raw & master dataset")
    sub = p.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync", help="Fetch/update ^NDX + macro signals and align to ^NDX calendar")
    p_sync.add_argument("--force", action="store_true", help="Force re-download ignoring <=1d cache")
    p_sync.set_defaults(func=cmd_sync)

    p_ins = sub.add_parser("inspect", help="Inspect master dataset columns and coverage")
    p_ins.add_argument("--json", action="store_true", help="Print full dataset_meta.json")
    p_ins.set_defaults(func=cmd_inspect)

    p_eval = sub.add_parser("eval", help="Backtest user strategy (.py) across 10y/20y/30y against baselines")
    p_eval.add_argument("--strategy", "-s", action="append", help="Path to user .py strategy file (can repeat)")
    p_eval.add_argument("--baselines", default="all", help="Comma-separated baselines or 'all' or 'none'")
    p_eval.add_argument("--windows", default="10y,20y,30y,20250101~20261130", help="Comma-separated windows (e.g. 10y,20y,30y,20250101~20261130,full)")
    p_eval.add_argument("--rate-mode", choices=["fixed", "dynamic"], default="fixed", help="Financing rate model")
    p_eval.add_argument("--financing-rate", type=float, default=0.05, help="Fixed annual borrow rate (default 0.05)")
    p_eval.add_argument("--borrow-spread", type=float, default=0.015, help="Spread over DTB3 in dynamic mode")
    p_eval.add_argument("--cash-yield", action="store_true", help="Earn DTB3 interest on uninvested cash (<1x)")
    p_eval.add_argument("--cost-bps", type=float, default=0.0, help="Transaction cost in bps per unit turnover")
    p_eval.add_argument("--min-leverage", type=float, default=0.0)
    p_eval.add_argument("--max-leverage", type=float, default=2.0)
    p_eval.add_argument("--name", default=None, help="Output report folder name under reports/")
    p_eval.add_argument("--reports-dir", default=DEFAULT_REPORTS_DIR)
    p_eval.add_argument("--sync", action="store_true", help="Sync dataset before running eval")
    p_eval.add_argument("--force", action="store_true", help="Force refresh during --sync")
    p_eval.add_argument("--skip-lookahead-check", action="store_true")
    p_eval.set_defaults(func=cmd_eval)
    return p


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
