import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from ndx_bench.strategy_api import check_lookahead_bias, load_strategy_from_file, validate_strategy_columns


class TestStrategyAPI(unittest.TestCase):
    def test_load_function_strategy_and_lookahead_pass(self):
        code = (
            "import pandas as pd\n"
            "NAME = 'causal_sma'\n"
            "REQUIRED_COLUMNS = ['close', 'sma_20']\n"
            "def generate_target_leverage(df):\n"
            "    return (df['close'] > df['sma_20']).astype(float)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "causal_sma.py")
            with open(p, "w", encoding="utf-8") as f:
                f.write(code)
            strat = load_strategy_from_file(p)
            self.assertEqual(strat.name, "causal_sma")

            idx = pd.bdate_range("2020-01-01", periods=1000)
            close = pd.Series(100.0 + np.cumsum(np.sin(np.arange(1000) * 0.05)), index=idx)
            df = pd.DataFrame({"close": close, "sma_20": close.rolling(20).mean()}, index=idx)
            self.assertEqual(validate_strategy_columns(strat, df), [])
            ok, _ = check_lookahead_bias(strat.fn, df)
            self.assertTrue(ok)

    def test_lookahead_leak_detected(self):
        idx = pd.bdate_range("2020-01-01", periods=1000)
        close = pd.Series(100.0 + np.arange(1000, dtype=float) * 0.1, index=idx)
        df = pd.DataFrame({"close": close}, index=idx)

        def leaky(d):
            # Uses global mean across full input -> changes when truncated!
            return (d["close"] > d["close"].mean()).astype(float)

        ok, msg = check_lookahead_bias(leaky, df)
        self.assertFalse(ok)
        self.assertIn("FAIL", msg)

    def test_markdown_rejected_with_guidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "idea.md")
            with open(p, "w", encoding="utf-8") as f:
                f.write("# My strategy\n")
            with self.assertRaises(ValueError):
                load_strategy_from_file(p)

    def test_load_multi_asset_weights_and_lookahead_pass(self):
        code = (
            "import pandas as pd\n"
            "NAME = 'multi_causal'\n"
            "REQUIRED_COLUMNS = ['close', 'sma_20']\n"
            "def generate_target_weights(df):\n"
            "    w_ndx = (df['close'] > df['sma_20']).astype(float)\n"
            "    return pd.DataFrame({'ndx': w_ndx, 'sgov': (1.0 - w_ndx).clip(lower=0.0)}, index=df.index)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "multi_causal.py")
            with open(p, "w", encoding="utf-8") as f:
                f.write(code)
            strat = load_strategy_from_file(p)
            self.assertEqual(strat.name, "multi_causal")

            idx = pd.bdate_range("2020-01-01", periods=1000)
            close = pd.Series(100.0 + np.cumsum(np.sin(np.arange(1000) * 0.05)), index=idx)
            df = pd.DataFrame({"close": close, "sma_20": close.rolling(20).mean()}, index=idx)
            ok, _ = check_lookahead_bias(strat.fn, df)
            self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
