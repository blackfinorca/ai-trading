import io
import unittest
import warnings
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import pandas as pd

import report_generator as rg


class ParseHelpersTest(unittest.TestCase):
    def test_parse_money_variants(self):
        self.assertAlmostEqual(rg._parse_money("$78.22"), 78.22)
        self.assertAlmostEqual(rg._parse_money("$64.92 (–17%)"), 64.92)
        self.assertTrue(np.isnan(rg._parse_money(None)))
        self.assertAlmostEqual(rg._parse_money(42), 42.0)

    def test_load_portfolio_from_csv_new_schema(self):
        positions = rg._load_portfolio_from_csv(rg.PORTFOLIO_CSV)
        tickers = [p.ticker for p in positions]
        self.assertEqual(tickers, ["AMKR", "PLAB", "ICHR", "AIP"])
        self.assertEqual(positions[0].entry_date, "2025-07-15")


class MetricsTest(unittest.TestCase):
    def test_max_drawdown(self):
        idx = pd.date_range("2024-01-01", periods=4, freq="D")
        equity = pd.Series([100.0, 90.0, 95.0, 110.0], index=idx)
        mdd, trough = rg.max_drawdown(equity)
        self.assertAlmostEqual(mdd, -0.1)
        self.assertEqual(trough, idx[1])


class HistoryFetchTest(unittest.TestCase):
    def test_fetch_history_synthetic_fallback_when_missing_dependency(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with patch("report_generator._YqTicker", None):
                df = rg.fetch_history(["ABC", "XYZ"], lookback_days=5)
        self.assertFalse(df.empty)
        self.assertIsInstance(df.columns, pd.MultiIndex)
        self.assertIn(("close", "ABC"), df.columns)
        self.assertEqual(df.attrs.get("data_source"), "synthetic")
        self.assertTrue(any("synthetic data" in str(w.message) for w in caught))

    def test_fetch_history_handles_crumb_failure(self):
        class FakeTicker:
            def __init__(self, symbols):
                self.symbols = symbols

            def history(self, *args, **kwargs):
                raise RuntimeError(
                    "Failed to obtain crumb. Ability to retrieve data will be significantly limited."
                )

        rg._YQ_DISABLED = False
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with patch("report_generator._YqTicker", FakeTicker):
                    df = rg.fetch_history(["ABC"], lookback_days=5)
            self.assertFalse(df.empty)
            self.assertEqual(df.attrs.get("data_source"), "synthetic")
            self.assertTrue(any("crumb" in str(w.message).lower() for w in caught))
            self.assertTrue(rg._YQ_DISABLED)

            with warnings.catch_warnings(record=True) as cached:
                warnings.simplefilter("always")
                with patch("report_generator._YqTicker", FakeTicker):
                    df2 = rg.fetch_history(["ABC"], lookback_days=5)
            self.assertFalse(df2.empty)
            self.assertEqual(df2.attrs.get("data_source"), "synthetic")
            self.assertTrue(any("skipping yahooquery" in str(w.message).lower() for w in cached))
        finally:
            rg._YQ_DISABLED = False


class ReportSmokeTest(unittest.TestCase):
    def test_print_report_offline(self):
        positions = rg._load_portfolio_from_csv(rg.PORTFOLIO_CSV)
        tickers = [p.ticker for p in positions] + rg.BENCHMARKS_TO_SHOW + [rg.BENCHMARK_FOR_CAPM]
        history = rg._synthetic_history(tickers, lookback_days=20)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rg.print_report(positions, cash_balance=rg.CASH_BALANCE, history_df=history)

        output = buf.getvalue()
        self.assertIn("Daily Results", output)
        self.assertIn("[ Holdings ]", output)
        self.assertIn("synthetic market data", output)


if __name__ == "__main__":
    unittest.main()
