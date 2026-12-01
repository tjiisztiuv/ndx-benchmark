import unittest
import numpy as np
import pandas as pd

from ndx_bench.calendar_align import align_series_to_calendar, audit_alignment, validate_master_dates
from ndx_bench.sources import parse_fred_csv, reconcile_ndx_sources


class TestCalendarAlign(unittest.TestCase):
    def test_monthly_pub_lag_prevents_lookahead(self):
        # Trading days spanning Jan-Mar 2024 (weekdays only)
        master_dates = pd.bdate_range("2024-01-02", "2024-03-01")
        # Monthly CPI stamped 2024-01-01 (3.1%) and 2024-02-01 (3.2%)
        monthly = pd.DataFrame(
            {"date": ["2024-01-01", "2024-02-01"], "value": [3.1, 3.2]}
        )
        aligned = align_series_to_calendar(
            monthly, master_dates, pub_lag_days=45, max_ffill_days=70
        )
        # 2024-01-01 + 45 days = 2024-02-15
        self.assertTrue(np.isnan(aligned.loc["2024-02-14"]))
        self.assertAlmostEqual(aligned.loc["2024-02-15"], 3.1)
        self.assertAlmostEqual(aligned.loc["2024-03-01"], 3.1)

    def test_weekend_release_lands_on_next_trading_day(self):
        # 2024-02-17 is Saturday; trading days are Fri 2024-02-16 and Mon 2024-02-19
        master_dates = pd.DatetimeIndex(["2024-02-16", "2024-02-19", "2024-02-20"])
        weekly = pd.DataFrame({"date": ["2024-02-12"], "value": [210000.0]})
        # 2024-02-12 + 5 days = 2024-02-17 (Saturday) -> available on 2024-02-19
        aligned = align_series_to_calendar(
            weekly, master_dates, pub_lag_days=5, max_ffill_days=14
        )
        self.assertTrue(np.isnan(aligned.loc["2024-02-16"]))
        self.assertAlmostEqual(aligned.loc["2024-02-19"], 210000.0)
        self.assertAlmostEqual(aligned.loc["2024-02-20"], 210000.0)

    def test_validate_master_dates_rejects_duplicates(self):
        idx = pd.DatetimeIndex(["2024-01-02", "2024-01-02"])
        with self.assertRaises(ValueError):
            validate_master_dates(idx)

    def test_parse_fred_csv_filters_dots_and_future(self):
        csv_txt = "DATE,DGS10\n2024-01-01,.\n2024-01-02,3.95\n2099-01-01,9.99\n"
        df = parse_fred_csv(csv_txt, max_date="2026-12-01")
        self.assertEqual(len(df), 1)
        self.assertAlmostEqual(df["value"].iloc[0], 3.95)

    def test_reconcile_ndx_patches_missing_and_flags_dispute(self):
        yf_df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-08-27", "2026-08-31"]),
                "open": [100.0, 102.0],
                "high": [101.0, 103.0],
                "low": [99.0, 101.0],
                "close": [100.0, 102.0],
                "volume": [1e9, 1e9],
            }
        )
        ak_df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-08-27", "2026-08-28", "2026-08-31"]),
                "open": [100.0, 101.0, 102.0],
                "high": [101.0, 102.0, 103.0],
                "low": [99.0, 100.0, 101.0],
                "close": [100.0, 101.0, 104.0],  # 08-28 patched; 08-31 >0.5% dispute
                "volume": [2e8, 2e8, 2e8],
            }
        )
        merged, stats = reconcile_ndx_sources(yf_df, ak_df)
        self.assertEqual(len(merged), 3)
        self.assertEqual(stats["patched_dates"], ["2026-08-28"])
        self.assertEqual(len(stats["disputed_dates"]), 1)
        row_28 = merged[merged["date"] == pd.Timestamp("2026-08-28")].iloc[0]
        self.assertEqual(row_28["source"], "akshare_sina")

    def test_audit_alignment_coverage(self):
        dates = pd.bdate_range("1995-01-02", "2025-01-02")
        df = pd.DataFrame({"full_sig": 1.0, "late_sig": np.nan}, index=dates)
        df.loc[df.index >= "2010-01-01", "late_sig"] = 2.0
        cov = audit_alignment(df, ["full_sig", "late_sig"], windows=(10, 20, 30))
        self.assertEqual(cov["full_sig"]["cov_30y_pct"], 100.0)
        self.assertEqual(cov["late_sig"]["cov_10y_pct"], 100.0)
        self.assertLess(cov["late_sig"]["cov_20y_pct"], 80.0)


if __name__ == "__main__":
    unittest.main()
