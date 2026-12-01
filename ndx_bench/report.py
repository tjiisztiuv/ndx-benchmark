"""Evaluation report generator (Markdown tables, CSV summaries, and PNG charts)."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ndx_bench.engine import BacktestConfig, BacktestResult
from ndx_bench.metrics import annual_returns_series


def _fmt_pct(v: float) -> str:
    return "N/A" if pd.isna(v) else f"{v * 100:+.2f}%"


def _fmt_num(v: float, digits: int = 2) -> str:
    return "N/A" if pd.isna(v) else f"{v:.{digits}f}"


def plot_window_comparison(
    results: List[BacktestResult],
    window_label: str,
    out_path: str,
    highlight_names: set[str],
) -> None:
    """Plot log-scale equity curve and drawdown comparison for one window."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 8.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    for res in results:
        eq = res.equity
        dd = (eq / eq.cummax() - 1.0) * 100.0
        is_user = res.strategy_name in highlight_names
        is_bh = res.strategy_name == "buy_hold"
        lw = 2.4 if is_user else (1.8 if is_bh else 1.2)
        ls = "--" if is_bh else "-"
        alpha = 1.0 if (is_user or is_bh) else 0.72
        zorder = 5 if is_user else (4 if is_bh else 2)

        ax1.plot(eq.index, eq.values, label=res.strategy_name, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder)
        ax2.plot(dd.index, dd.values, label=res.strategy_name, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder)

    ax1.set_yscale("log")
    ax1.set_title(f"Nasdaq-100 (^NDX) Strategy Benchmark — {window_label.upper()} ({results[0].start_date} ~ {results[0].end_date})")
    ax1.set_ylabel("NAV (log scale, start=1.0)")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5, ncol=2)

    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_evaluation_report(
    out_dir: str,
    *,
    window_order: List[str],
    summaries_by_window: Dict[str, List[Dict[str, Any]]],
    results_by_window: Dict[str, List[BacktestResult]],
    highlight_names: set[str],
    lookahead_checks: Dict[str, str],
    config: BacktestConfig,
    meta: Dict[str, Any],
) -> str:
    """Write Markdown report, CSV tables, and PNG comparison charts to ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    lines: List[str] = []

    lines.append("# Nasdaq-100 (^NDX) Multi-Horizon Strategy Benchmark Report")
    lines.append("")
    lines.append(f"- **Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- **Dataset Span**: `{meta.get('start_date')}` → `{meta.get('end_date')}` ({meta.get('rows')} trading days)")
    lines.append(
        f"- **Execution Model**: T+1 close-to-close | Leverage `[{config.min_leverage:.1f}x, {config.max_leverage:.1f}x]` | "
        f"Financing `{config.rate_mode}` ({config.financing_rate*100:.1f}% fixed / spread {config.borrow_spread*100:.1f}%) | "
        f"Cash yield `{config.cash_yield}` | Cost `{config.cost_bps:.1f} bps`"
    )
    if lookahead_checks:
        lines.append("- **Look-ahead Self-Check**:")
        for sname, msg in lookahead_checks.items():
            lines.append(f"  - `{sname}`: {msg}")
    lines.append("")

    for win in window_order:
        rows = summaries_by_window.get(win, [])
        res_list = results_by_window.get(win, [])
        if not rows or not res_list:
            continue

        # Save summary CSV
        df_sum = pd.DataFrame([{k: v for k, v in r.items() if k != "crises"} for r in rows])
        df_sum.to_csv(os.path.join(out_dir, f"summary_{win}.csv"), index=False)

        # Save annual returns CSV
        ann_cols = [annual_returns_series(r) for r in res_list]
        pd.concat(ann_cols, axis=1).to_csv(os.path.join(out_dir, f"annual_returns_{win}.csv"))

        # Save chart
        chart_name = f"equity_compare_{win}.png"
        plot_window_comparison(res_list, win, os.path.join(out_dir, chart_name), highlight_names)

        bh_row = next((r for r in rows if r["strategy"] == "buy_hold"), None)
        bh_cagr = bh_row["cagr"] if bh_row else float("nan")

        lines.append(f"## {win.upper()} Window ({rows[0]['start_date']} ~ {rows[0]['end_date']}, {rows[0]['n_days']} days)")
        lines.append("")
        lines.append("| Strategy | Final NAV | CAGR | vs B&H | Ann Vol | Sharpe(2%) | Sortino | MaxDD | Calmar | AvgLev | Turnover/yr | MonthWin |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        # Sort user strategies first or keep order; bold user strategies
        for r in rows:
            name = f"**{r['strategy']}**" if r["strategy"] in highlight_names else r["strategy"]
            excess = r["cagr"] - bh_cagr if not pd.isna(bh_cagr) else float("nan")
            lines.append(
                f"| {name} | {r['final_nav']:.2f}x | {_fmt_pct(r['cagr'])} | {_fmt_pct(excess)} | "
                f"{_fmt_pct(r['ann_vol'])} | {_fmt_num(r['sharpe_2pct'])} | {_fmt_num(r['sortino'])} | "
                f"{_fmt_pct(r['max_dd'])} | {_fmt_num(r['calmar'])} | {r['avg_leverage']:.2f}x | "
                f"{r['ann_turnover']:.2f}x | {_fmt_pct(r['monthly_win_rate'])} |"
            )
        lines.append("")
        lines.append(f"![{win} equity comparison]({chart_name})")
        lines.append("")

        # Crisis breakdown if any episode fell in window
        crisis_names = list(rows[0].get("crises", {}).keys())
        if crisis_names:
            lines.append(f"### {win.upper()} Crisis Stress Episodes")
            lines.append("")
            lines.append("| Strategy | " + " | ".join(f"{c} (Ret / DD)" for c in crisis_names) + " |")
            lines.append("|---|" + "|".join("---:" for _ in crisis_names) + "|")
            for r in rows:
                name = f"**{r['strategy']}**" if r["strategy"] in highlight_names else r["strategy"]
                cells = []
                for c in crisis_names:
                    cd = r["crises"].get(c, {})
                    cells.append(f"{cd.get('strat_ret_pct', 0):+.1f}% / {cd.get('strat_dd_pct', 0):.1f}%")
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
            lines.append("")

    # Macro coverage section
    cov = meta.get("macro_coverage", {})
    if cov:
        lines.append("## Macro & Cross-Asset Calendar Alignment Coverage")
        lines.append("")
        lines.append("| Signal | First Valid | Last Valid | 10y Cov | 20y Cov | 30y Cov | Full Cov |")
        lines.append("|---|---|---|---:|---:|---:|---:|")
        for col, info in cov.items():
            lines.append(
                f"| `{col}` | {info.get('first_valid_date')} | {info.get('last_valid_date')} | "
                f"{info.get('cov_10y_pct', 0):.1f}% | {info.get('cov_20y_pct', 0):.1f}% | "
                f"{info.get('cov_30y_pct', 0):.1f}% | {info.get('full_coverage_pct', 0):.1f}% |"
            )
        lines.append("")

    report_path = os.path.join(out_dir, "report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return report_path
