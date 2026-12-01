import unittest
import numpy as np
import pandas as pd

from ndx_bench.cli import _parse_windows
from ndx_bench.engine import BacktestConfig, run_backtest_window
from ndx_bench.metrics import calc_cagr, calc_drawdown_stats, summarize_result


class TestBacktestEngine(unittest.TestCase):
    def _make_df(self, closes, us3m=0.0):
        idx = pd.bdate_range("2020-01-01", periods=len(closes))
        return pd.DataFrame({"close": closes, "us3m": us3m}, index=idx)

    def test_t_plus_1_execution(self):
        # Day 0->1: +10%; Day 1->2: +10%. Signal is 0 on day 0, 1.0 on day 1.
        df = self._make_df([100.0, 110.0, 121.0])
        sig = pd.Series([0.0, 1.0, 1.0], index=df.index)
        res = run_backtest_window(df, sig, strategy_name="test", config=BacktestConfig(financing_rate=0.0))
        # Day 1 uses signal[0]=0 -> return 0; Day 2 uses signal[1]=1 -> return +10%
        self.assertAlmostEqual(res.strategy_returns.iloc[1], 0.0)
        self.assertAlmostEqual(res.strategy_returns.iloc[2], 0.10)
        self.assertAlmostEqual(res.equity.iloc[-1], 1.10)

    def test_financing_cost_and_cash_yield(self):
        df = self._make_df([100.0, 100.0, 100.0], us3m=5.04)  # 5.04% -> 0.0002/day
        # 2x leverage: borrow 1x at 5.04% fixed -> -0.0002/day on day 1 and day 2
        sig2 = pd.Series([2.0, 2.0, 2.0], index=df.index)
        res2 = run_backtest_window(
            df, sig2, strategy_name="lev2",
            config=BacktestConfig(rate_mode="fixed", financing_rate=0.0504, trading_days=252),
        )
        self.assertAlmostEqual(res2.strategy_returns.iloc[1], -0.0002)

        # 0x leverage with cash_yield=True earns DTB3 (5.04% / 252 = +0.0002/day)
        sig0 = pd.Series([0.0, 0.0, 0.0], index=df.index)
        res0 = run_backtest_window(
            df, sig0, strategy_name="cash",
            config=BacktestConfig(cash_yield=True, trading_days=252),
        )
        self.assertAlmostEqual(res0.strategy_returns.iloc[1], 0.0002)

    def test_window_slicing_10y_20y_30y_and_custom_range(self):
        idx = pd.bdate_range("1990-01-01", "2026-11-30")
        close = pd.Series(np.linspace(100.0, 1000.0, len(idx)), index=idx)
        df = pd.DataFrame({"close": close}, index=idx)
        sig = pd.Series(1.0, index=idx)
        for yr in (10, 20, 30):
            res = run_backtest_window(df, sig, strategy_name="bh", years=yr)
            self.assertEqual(res.window_label, f"{yr}y")
            self.assertGreaterEqual(pd.Timestamp(res.start_date), pd.Timestamp("2026-11-30") - pd.DateOffset(years=yr))

        specs = _parse_windows("10y,20250101~20261130,full")
        self.assertEqual(specs[1].label, "20250101~20261130")
        res_custom = run_backtest_window(
            df,
            sig,
            strategy_name="bh",
            start_date=specs[1].start_date,
            end_date=specs[1].end_date,
            window_label=specs[1].label,
        )
        self.assertEqual(res_custom.window_label, "20250101~20261130")
        self.assertGreaterEqual(res_custom.start_date, "2025-01-01")
        self.assertLessEqual(res_custom.end_date, "2026-11-30")

    def test_metrics_drawdown_and_cagr(self):
        idx = pd.bdate_range("2020-01-01", periods=253)
        eq = pd.Series(np.linspace(1.0, 1.21, 253), index=idx)
        self.assertAlmostEqual(calc_cagr(eq, trading_days=252), 0.21, places=5)

        dd_eq = pd.Series([1.0, 1.2, 0.9, 1.0, 1.25], index=idx[:5])
        stats = calc_drawdown_stats(dd_eq)
        self.assertAlmostEqual(stats["max_dd"], -0.25)
        self.assertEqual(stats["max_underwater_days"], 2)

    def test_multi_asset_t_plus_1_scaling_and_no_double_cash_yield(self):
        idx = pd.bdate_range("2020-01-01", periods=4)
        df = pd.DataFrame(
            {
                "close": [100.0, 110.0, 110.0, 121.0],  # day1 +10%, day2 0%, day3 +10%
                "gld_ret_1d": [np.nan, np.nan, 0.05, 0.05],  # day1 unavailable -> weight forced 0
                "sgov_ret_1d": [0.0, 0.0002, 0.0002, 0.0002],
                "us3m": [5.04, 5.04, 5.04, 5.04],  # 0.0002/day
            },
            index=idx,
        )
        # Day 0: 0.5 ndx + 0.5 sgov (sum=1.0 -> cash_income=0 even if cash_yield=True)
        # Day 1: 1.5 ndx + 1.5 gold (sum=3.0 -> clipped proportionally to max_leverage=2.0 -> 1.0 ndx + 1.0 gold)
        weights = pd.DataFrame(
            {
                "ndx": [0.5, 1.5, 1.0, 1.0],
                "gold": [0.0, 1.5, 0.0, 0.0],
                "sgov": [0.5, 0.0, 0.0, 0.0],
            },
            index=idx,
        )
        res = run_backtest_window(
            df,
            weights,
            strategy_name="multi",
            config=BacktestConfig(
                max_leverage=2.0,
                rate_mode="fixed",
                financing_rate=0.0504,
                cash_yield=True,
                trading_days=252,
            ),
        )
        # Day 1 uses Day 0 weights (0.5 ndx, 0.5 sgov): 0.5*0.10 + 0.5*0.0002 = 0.0501 (no extra cash_income)
        self.assertAlmostEqual(res.strategy_returns.iloc[1], 0.0501)
        # Day 2 uses scaled Day 1 weights (1.0 ndx, 1.0 gold): 1.0*0.0 + 1.0*0.05 - 1.0*0.0002 = 0.0498
        self.assertAlmostEqual(res.strategy_returns.iloc[2], 0.0498)
        self.assertIsNotNone(res.applied_weights)
        self.assertAlmostEqual(res.applied_leverage.iloc[2], 2.0)


if __name__ == "__main__":
    unittest.main()
