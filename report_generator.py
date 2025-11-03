# requirements:
# numpy==2.3.2
# pandas==2.2.2
# yahooquery==2.3.7
# matplotlib==3.8.4  # included for your env; not used in this text report

import math
import re
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
try:
    from yahooquery import Ticker as _YqTicker
    _YQ_IMPORT_ERROR: Optional[Exception] = None
except ImportError as exc:  # pragma: no cover - env-dependent
    _YqTicker = None
    _YQ_IMPORT_ERROR = exc

_YQ_DISABLED = False  # toggled after remote data fetch failures

# ===============================
# 👇 USER CONFIG — EDIT JUST THIS
# ===============================
LOOKBACK_DAYS = 60                 # trading days used for stats
RISK_FREE_RATE_DAILY = 0.0         # e.g., 5% annual ≈ 0.05/252
BENCHMARK_FOR_CAPM = "^GSPC"       # benchmark for beta/alpha & S&P comparison
BENCHMARKS_TO_SHOW = ["IWO", "XBI"]  # extra refs under [Price & Volume]
CASH_BALANCE = 209             # uninvested cash to show in Snapshot

# Base dollars for the S&P “$… in S&P 500 (same window)” line
BENCHMARK_BASE = 500.0

# --------- EDIT YOUR PORTFOLIO HERE ---------
# Quick edit: modify `portfolio.csv` in this folder (recommended).
# The script will read that file if present. If not, it will fall back
# to the embedded sample below.
#
# Market data is pulled via yahooquery when available. In offline or
# dependency-limited environments, the script auto-generates synthetic
# prices/volumes so it still runs end-to-end.
#
# Supported CSV formats (by header):
#   1) Ticker,Shares,Entry,Date,Stop,Take Profit[,Rationale]
#   2) Ticker,Shares,Entry,Stop[,Rationale]           (backward-compatible)
#
# Notes:
# - You may include $ signs and notes like “(–15%)” in price fields.
# - Lines starting with # are ignored.
# - Rationale is optional and can contain commas.
PORTFOLIO_FILE = "portfolio.csv"
_SCRIPT_DIR = Path(__file__).resolve().parent

PORTFOLIO_CSV = """
Ticker,Shares,Entry,Date,Stop,Take Profit,Rationale
AMKR,1,$24.31,2025-07-15,$22.9 (–16%),$28,OSAT leverage + U.S. AZ site ramp; Apple anchor customer
PLAB,3,$22.24,2025-07-10,$20.5 (–12%),$26,Photomasks; cyclical upturn, AI/foundry mix
ICHR,6,$16.55,2025-07-05,$15.45 (–20%),$20,Semi-cap subsystems recovery; margin mean-revert
AIP,6,$8.86,2025-06-30,$8.05 (–22%),$11,NoC IP optionality into AI chiplet cycle
"""
# ===============================
# (no need to edit below this line)
# ===============================


@dataclass
class Position:
    ticker: str
    shares: float
    entry: float
    entry_date: Optional[str] = None  # ISO date string, e.g., 2025-07-22
    stop: float = np.nan
    take_profit: float = np.nan
    rationale: str = ""


# --- helpers ---
def _parse_money(x) -> float:
    """Accepts '78.22', '$78.22', '$64.92 (–17%)' etc."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).replace("$", "").replace(",", "").strip()
    s = re.sub(r"\(.*?\)", "", s).strip()  # drop (–15%) notes if present
    return float(s)

def _parse_date(x) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    if not s:
        return None
    try:
        d = pd.to_datetime(s, errors="raise").date()
        return d.isoformat()
    except Exception:
        # keep as raw string if parsing fails, but not empty
        return s

def _load_portfolio_from_csv(csv_text: str) -> List[Position]:
    """
    Robust loader that tolerates commas in the Rationale column.
    It splits each data line into: Ticker, Shares, Entry, Stop, Rationale(rest).
    """
    lines = [ln.strip() for ln in csv_text.strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("PORTFOLIO_CSV is empty.")
    header = lines[0]
    hdr_parts_raw = [h.strip() for h in header.split(",")]
    hdr_parts = [h.lower() for h in hdr_parts_raw]

    # Detect schema
    NEW_SCHEMA = ["ticker", "shares", "entry", "date", "stop", "take profit"]
    OLD_SCHEMA = ["ticker", "shares", "entry", "stop"]
    has_new = all((i < len(hdr_parts) and hdr_parts[i] == NEW_SCHEMA[i]) for i in range(min(len(hdr_parts), len(NEW_SCHEMA)))) and len(hdr_parts) >= 6
    has_old = all((i < len(hdr_parts) and hdr_parts[i] == OLD_SCHEMA[i]) for i in range(min(len(hdr_parts), len(OLD_SCHEMA)))) and len(hdr_parts) >= 4
    if not (has_new or has_old):
        raise ValueError(
            "CSV header must start with either:\n"
            "  - Ticker,Shares,Entry,Date,Stop,Take Profit[,Rationale]\n"
            "  - Ticker,Shares,Entry,Stop[,Rationale]"
        )

    rows: List[Position] = []
    for idx, ln in enumerate(lines[1:], start=2):  # human-readable line numbers
        if ln.startswith("#"):
            continue
        if has_new:
            parts = [p.strip() for p in ln.split(",", 6)]  # split at most 6 times
            if len(parts) < 6:
                raise ValueError(f"Line {idx} malformed (needs at least 6 fields): {ln}")
            ticker, shares, entry, date_s, stop, takep = parts[:6]
            rationale = parts[6] if len(parts) > 6 else ""
            if not ticker:
                raise ValueError(f"Line {idx}: empty ticker.")
            try:
                shares_f = float(shares)
            except Exception:
                raise ValueError(f"Line {idx}: Shares must be numeric, got {shares!r}")
            entry_f = _parse_money(entry)
            stop_f  = _parse_money(stop)
            takep_f = _parse_money(takep)
            edate   = _parse_date(date_s)
            rows.append(
                Position(
                    ticker=ticker.upper(),
                    shares=shares_f,
                    entry=entry_f,
                    entry_date=edate,
                    stop=stop_f,
                    take_profit=takep_f,
                    rationale=rationale,
                )
            )
        else:
            # old schema: Ticker,Shares,Entry,Stop[,Rationale]
            parts = [p.strip() for p in ln.split(",", 4)]  # split at most 4 times
            if len(parts) < 4:
                raise ValueError(f"Line {idx} malformed (needs at least 4 fields): {ln}")
            ticker, shares, entry, stop = parts[:4]
            rationale = parts[4] if len(parts) > 4 else ""
            if not ticker:
                raise ValueError(f"Line {idx}: empty ticker.")
            try:
                shares_f = float(shares)
            except Exception:
                raise ValueError(f"Line {idx}: Shares must be numeric, got {shares!r}")
            entry_f = _parse_money(entry)
            stop_f  = _parse_money(stop)
            rows.append(
                Position(
                    ticker=ticker.upper(),
                    shares=shares_f,
                    entry=entry_f,
                    entry_date=None,
                    stop=stop_f,
                    take_profit=np.nan,
                    rationale=rationale,
                )
            )
    if not rows:
        raise ValueError("No valid positions parsed from PORTFOLIO_CSV.")
    return rows


def _load_portfolio() -> List[Position]:
    """Load portfolio strictly from `PORTFOLIO_FILE`.

    Prefer the on-disk CSV; fall back to the embedded sample for convenience.
    """
    candidates = [Path(PORTFOLIO_FILE), _SCRIPT_DIR / PORTFOLIO_FILE]
    p = next((c for c in candidates if c.exists()), None)
    if p is None:
        warnings.warn(
            f"Missing {PORTFOLIO_FILE}. Using embedded sample portfolio.",
            RuntimeWarning,
        )
        return _load_portfolio_from_csv(PORTFOLIO_CSV)
    text = p.read_text(encoding="utf-8")
    return _load_portfolio_from_csv(text)


# --- risk/return ---
def today_str() -> str:
    return datetime.now().date().isoformat()

def max_drawdown(equity: pd.Series) -> Tuple[float, Optional[pd.Timestamp]]:
    if equity.isna().all() or len(equity) < 2:
        return np.nan, None
    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    mdd = dd.min()
    trough_date = dd.idxmin() if not dd.empty else None
    return float(mdd), trough_date

def sharpe_sortino(returns: pd.Series, rf_daily: float = 0.0) -> Dict[str, float]:
    r = returns.dropna()
    if len(r) < 2:
        return {k: np.nan for k in ["sharpe_p", "sharpe_ann", "sortino_p", "sortino_ann"]}
    excess = r - rf_daily
    mu = excess.mean()
    sd = excess.std(ddof=1)
    downside = excess.copy()
    downside[downside > 0] = 0.0
    dd = downside.std(ddof=1)
    sharpe_p  = mu / sd if sd and not np.isclose(sd, 0) else np.nan
    sortino_p = mu / dd if dd and not np.isclose(dd, 0) else np.nan
    k = math.sqrt(252)
    return {
        "sharpe_p": sharpe_p,
        "sharpe_ann": sharpe_p * k if pd.notna(sharpe_p) else np.nan,
        "sortino_p": sortino_p,
        "sortino_ann": sortino_p * k if pd.notna(sortino_p) else np.nan,
    }

def capm_stats(port_rets: pd.Series, bench_rets: pd.Series, rf_daily: float = 0.0) -> Dict[str, float]:
    x = (bench_rets - rf_daily).dropna()
    y = (port_rets.reindex_like(bench_rets) - rf_daily).dropna()
    df = pd.concat([x, y], axis=1).dropna()
    if df.shape[0] < 5:
        return {"beta": np.nan, "alpha_ann": np.nan, "r2": np.nan, "obs": df.shape[0]}
    xb = df.iloc[:, 0].values
    yb = df.iloc[:, 1].values
    beta = float(np.cov(xb, yb, ddof=1)[0, 1] / np.var(xb, ddof=1))
    intercept = yb.mean() - beta * xb.mean()      # daily alpha
    r = np.corrcoef(xb, yb)[0, 1]
    return {
        "beta": beta,
        "alpha_ann": float(intercept * 252),
        "r2": float(r ** 2),
        "obs": df.shape[0],
    }


# --- data fetch / transforms ---
def _empty_history(tickers: List[str]) -> pd.DataFrame:
    """Return an empty history frame with the expected multi-indexed columns."""
    cols = pd.MultiIndex.from_product([["close", "volume"], tickers])
    hist = pd.DataFrame(columns=cols)
    hist.index.name = "date"
    hist.attrs["data_source"] = "empty"
    return hist


def _synthetic_history(tickers: List[str], lookback_days: int) -> pd.DataFrame:
    """
    Build deterministic synthetic pricing/volume data.

    This keeps the script functional when the network or yahooquery
    are unavailable – critical for automated environments and tests.
    """
    unique = sorted(set(tickers))
    if not unique:
        return _empty_history([])

    periods = max(lookback_days, 10)
    end = datetime.now(timezone.utc)
    dates = pd.date_range(end=end, periods=periods, freq="B").tz_localize(None)

    data: Dict[Tuple[str, str], np.ndarray] = {}
    for tk in unique:
        seed = abs(hash(tk)) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        base_price = rng.uniform(20.0, 200.0)
        shocks = rng.normal(loc=0.0008, scale=0.02, size=len(dates))
        prices = base_price * np.cumprod(1 + shocks)
        volumes = rng.integers(150_000, 1_500_000, size=len(dates))
        data[("close", tk)] = prices
        data[("volume", tk)] = volumes

    df = pd.DataFrame(data, index=dates)
    df.index.name = "date"
    df.attrs["data_source"] = "synthetic"
    return df


def _slice_history(history: pd.DataFrame, key: str) -> pd.DataFrame:
    """Safely extract `close`/`volume` level; returns empty frame when missing."""
    if not isinstance(history, pd.DataFrame):
        return pd.DataFrame()
    if not isinstance(history.columns, pd.MultiIndex):
        return pd.DataFrame(index=history.index)
    if key not in history.columns.get_level_values(0):
        return pd.DataFrame(index=history.index)
    return history[key]


def fetch_history(tickers: List[str], lookback_days: int = LOOKBACK_DAYS) -> pd.DataFrame:
    global _YQ_DISABLED
    if not tickers:
        return _empty_history([])

    unique = sorted(set(tickers))

    def _synthetic_with_notice(message: Optional[str]) -> pd.DataFrame:
        if message:
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        return _synthetic_history(unique, lookback_days)

    if _YqTicker is None:
        return _synthetic_with_notice(
            "Missing optional dependency 'yahooquery'; falling back to synthetic data."
        )

    if _YQ_DISABLED:
        return _synthetic_with_notice(
            "Skipping yahooquery fetch after earlier failures; using synthetic data."
        )

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=lookback_days * 2)  # cushion for weekends/holidays

    try:
        history = _YqTicker(unique).history(
            interval="1d",
            start=start.date().isoformat(),
            end=end.date().isoformat(),
        )

        if isinstance(history, dict):
            errors = []
            if "error" in history:
                errors.append(str(history.get("error")))
            for tk, payload in history.items():
                if isinstance(payload, dict) and "error" in payload:
                    errors.append(f"{tk}: {payload['error']}")
            if errors:
                raise RuntimeError("; ".join(errors))
            history = pd.DataFrame(history)

        if not isinstance(history, pd.DataFrame) or history.empty:
            return _empty_history(unique)

        if isinstance(history.index, pd.MultiIndex):
            hist_df = history.reset_index()
        else:
            hist_df = history.reset_index().rename(columns={"index": "date"})
            if "symbol" not in hist_df.columns and unique:
                hist_df["symbol"] = unique[0]

        # Normalise expected column names
        if "date" not in hist_df.columns and "timestamp" in hist_df.columns:
            hist_df = hist_df.rename(columns={"timestamp": "date"})

        hist_df["date"] = pd.to_datetime(hist_df["date"]).dt.tz_localize(None)
        hist_df = hist_df.dropna(subset=["date", "symbol"]).drop_duplicates(subset=["date", "symbol"], keep="last")
        hist_df = hist_df[hist_df["symbol"].isin(unique)]

        price_col = "adjclose" if "adjclose" in hist_df.columns else "close"
        if price_col not in hist_df.columns:
            raise RuntimeError("yahooquery history response missing price column")
        close = hist_df.pivot(index="date", columns="symbol", values=price_col)
        if "volume" in hist_df.columns:
            volume = hist_df.pivot(index="date", columns="symbol", values="volume")
        else:
            volume = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
        close = close.reindex(columns=unique, fill_value=np.nan)
        volume = volume.reindex(columns=unique, fill_value=np.nan)

        df = pd.concat({"close": close, "volume": volume}, axis=1).sort_index()
        df.attrs["data_source"] = "yahooquery"
        return df
    except Exception as exc:
        msg = str(exc).lower()
        if "crumb" in msg:
            _YQ_DISABLED = True
            return _synthetic_with_notice(
                "Yahoo Finance crumb handshake failed; using synthetic price history instead."
            )
        warnings.warn(
            f"Market data download failed ({exc!r}); using synthetic fallback.",
            RuntimeWarning,
        )
        return _synthetic_history(unique, lookback_days)

def build_equity_curve(close_df: pd.DataFrame, positions: List[Position], cash: float = 0.0) -> pd.Series:
    tickers = [p.ticker for p in positions]
    available = [t for t in tickers if t in close_df.columns]
    if not available:
        return pd.Series(dtype=float)
    shares_map = {p.ticker: p.shares for p in positions}
    price_mat = close_df[available]
    position_values = price_mat.apply(lambda col: col * shares_map[col.name])
    return position_values.sum(axis=1) + cash

def daily_returns(series: pd.Series) -> pd.Series:
    return series.pct_change().dropna()


# --- formatting ---
def _fmt_money(x: float) -> str:
    return f"${x:>10,.2f}"

def _fmt_pct(x: float) -> str:
    return f"{x*100:>6.2f}%"

def _fmt_money_na(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return f"{'—':>10}"
    return _fmt_money(float(x))

def _fmt_date(s: Optional[str]) -> str:
    return s if s else "—"


# --- report ---
def print_report(
    positions: List[Position],
    cash_balance: float = 0.0,
    history_df: Optional[pd.DataFrame] = None,
):
    tickers = [p.ticker for p in positions]
    all_to_fetch = sorted(set(tickers + BENCHMARKS_TO_SHOW + [BENCHMARK_FOR_CAPM]))
    hist = history_df if history_df is not None else fetch_history(all_to_fetch, LOOKBACK_DAYS)
    data_source = hist.attrs.get("data_source", "yahooquery")
    close = _slice_history(hist, "close")
    vol = _slice_history(hist, "volume")

    # Portfolio equity & returns
    close_for_positions = close[[c for c in tickers if c in close.columns]].dropna(how="all") if not close.empty else pd.DataFrame()
    equity = build_equity_curve(close_for_positions, positions, cash=cash_balance)
    port_rets = daily_returns(equity)

    # Risk & return
    mdd, mdd_date = max_drawdown(equity)
    rr = sharpe_sortino(port_rets, RISK_FREE_RATE_DAILY)

    # CAPM
    if BENCHMARK_FOR_CAPM in close.columns:
        bench_close = close[BENCHMARK_FOR_CAPM].dropna()
    else:
        bench_close = pd.Series(dtype=float)
    bench_rets = daily_returns(bench_close)
    capm = capm_stats(port_rets, bench_rets, RISK_FREE_RATE_DAILY)

    # === $BENCHMARK_BASE in S&P comparison ===
    # Align to dates where BOTH equity and S&P have values
    if len(bench_close) and len(equity):
        align = pd.concat([bench_close.rename("sp"), equity.rename("eq")], axis=1).dropna()
        if len(align):
            sp_indexed = (align["sp"] / align["sp"].iloc[0]) * BENCHMARK_BASE
            sp_base_latest = float(sp_indexed.iloc[-1])
        else:
            sp_base_latest = np.nan
    else:
        sp_base_latest = np.nan

    latest_equity = float(equity.iloc[-1]) if len(equity) else 0.0

    # Print
    print("=" * 63)
    print(f"Daily Results — {today_str()}")
    print("=" * 63)
    if data_source == "synthetic":
        print("Note: using synthetic market data (offline fallback).\n")

    print("\n[ Price & Volume ]")
    print(f"{'Ticker':<16}{'Close':>10}    {'% Chg':>6}          {'Volume':>10}")
    print("-" * 49)

    def _row_line(tk: str):
        c = close.get(tk, pd.Series(dtype=float)).dropna() if not close.empty else pd.Series(dtype=float)
        v = vol.get(tk, pd.Series(dtype=float)).dropna() if not vol.empty else pd.Series(dtype=float)
        c_last = c.iloc[-1] if len(c) else np.nan
        c_prev = c.iloc[-2] if len(c) >= 2 else np.nan
        chg = (c_last / c_prev - 1.0) if pd.notna(c_last) and pd.notna(c_prev) and c_prev != 0 else np.nan
        v_last = v.iloc[-1] if len(v) else np.nan
        c_fmt = f"{c_last:>10.2f}" if pd.notna(c_last) else f"{'—':>10}"
        chg_fmt = f"{chg*100:>6.2f}%" if pd.notna(chg) else "     — "
        v_fmt = f"{int(v_last):>10,}" if pd.notna(v_last) else f"{'—':>10}"
        print(f"{tk:<16}{c_fmt}    {chg_fmt:>6}       {v_fmt}")

    for tk in tickers + [b for b in BENCHMARKS_TO_SHOW if b not in tickers]:
        _row_line(tk)
    print()

    print("[ Risk & Return ]")
    if pd.notna(mdd):
        dstr = mdd_date.date() if mdd_date else "—"
        print(f"Max Drawdown: {mdd:>29.2%}   on {dstr}")
    else:
        print("Max Drawdown:                         —")
    print(f"Sharpe Ratio (period):{rr['sharpe_p']:>21.4f}")
    print(f"Sharpe Ratio (annualized):{rr['sharpe_ann']:>16.4f}")
    print(f"Sortino Ratio (period):{rr['sortino_p']:>20.4f}")
    print(f"Sortino Ratio (annualized):{rr['sortino_ann']:>15.4f}")
    print()

    print("[ CAPM vs Benchmarks ]")
    print(f"Beta (daily) vs {BENCHMARK_FOR_CAPM}: {capm['beta']:>18.4f}")
    print(f"Alpha (annualized) vs {BENCHMARK_FOR_CAPM}:{capm['alpha_ann']*100:>10.2f}%")
    print(f"R\u00b2 (fit quality):{capm['r2']:>28.3f}     Obs: {int(capm['obs'])}")
    if capm['obs'] < 30 or (pd.notna(capm['r2']) and capm['r2'] < 0.3):
        print("  Note: Short sample and/or low R² — alpha/beta may be unstable.")
    print()

    print("[ Snapshot ]")
    print(f"Latest Portfolio Equity:             {_fmt_money(latest_equity)}")
    if pd.notna(sp_base_latest):
        print(f"${BENCHMARK_BASE:.0f} in S&P 500 (same window): {_fmt_money(sp_base_latest)}")
    else:
        print(f"${BENCHMARK_BASE:.0f} in S&P 500 (same window): —")
    print(f"Cash Balance:                        {_fmt_money(cash_balance)}")
    print()

    print("[ Holdings ]")
    print(
        f"  {'ticker':<6}  {'shares':<8}  {'entry':<10}  {'date':<10}  "
        f"{'cost_basis':<12}  {'stop':<10}  {'take_profit':<12}"
    )
    for p in positions:
        cost_basis = p.shares * p.entry
        print(
            f"  {p.ticker:<6}  {p.shares:<8.1f}  {p.entry:<10.2f}  {(_fmt_date(p.entry_date)):<10}  "
            f"{cost_basis:<12.2f}  {(_fmt_money_na(p.stop)).strip():<10}  {(_fmt_money_na(p.take_profit)).strip():<12}"
        )
    print()


def main():
    positions = _load_portfolio()
    print_report(positions, cash_balance=CASH_BALANCE)


if __name__ == "__main__":
    main()
