"""
Mean-Reversion Strategy Backtest
=================================
Tests a simple mean-reversion strategy on any ticker:
  - LONG:  Buy at low_price, sell at high_price
  - SHORT: Short at high_price, cover at low_price
  - COMBINED: Alternates between long and short positions

Usage:
    python mean_reversion_backtest.py

Or import and call directly:
    from mean_reversion_backtest import backtest
    backtest(ticker="CRSP", low_price=50, high_price=55, days_back=50, interval="1d")

Requirements:
    pip install yfinance pandas
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional


# =========================================================================
# DATA STRUCTURES
# =========================================================================

@dataclass
class Trade:
    """A single completed round trip."""
    direction: str          # "LONG" or "SHORT"
    entry_date: str
    entry_price: float
    exit_date: str
    exit_price: float
    shares: int
    borrow_cost: float = 0.0  # only nonzero for shorts

    @property
    def pnl(self) -> float:
        if self.direction == "LONG":
            return (self.exit_price - self.entry_price) * self.shares
        else:  # SHORT
            return (self.entry_price - self.exit_price) * self.shares - self.borrow_cost

    @property
    def hold_duration(self) -> str:
        """Human-readable hold time. Handles both daily and intraday."""
        d1 = pd.to_datetime(self.entry_date)
        d2 = pd.to_datetime(self.exit_date)
        delta = d2 - d1
        total_hours = delta.total_seconds() / 3600
        if total_hours < 24:
            return f"{total_hours:.1f}h"
        else:
            days = total_hours / 24
            return f"{days:.1f}d"

    @property
    def hold_calendar_days(self) -> float:
        """Calendar days held, used for borrow-cost calculation."""
        d1 = pd.to_datetime(self.entry_date)
        d2 = pd.to_datetime(self.exit_date)
        return (d2 - d1).total_seconds() / 86400


@dataclass
class StrategyResult:
    """Results from running one strategy."""
    name: str
    trades: list = field(default_factory=list)
    open_position: Optional[dict] = None
    final_price: float = 0.0
    final_date: Optional[str] = None
    borrow_rate: float = 0.0

    @property
    def realized_pnl(self) -> float:
        return sum(t.pnl for t in self.trades)

    @property
    def unrealized_pnl(self) -> float:
        if not self.open_position:
            return 0.0
        op = self.open_position
        if op["direction"] == "LONG":
            return (self.final_price - op["entry_price"]) * op["shares"]
        else:
            gross = (op["entry_price"] - self.final_price) * op["shares"]
            # Subtract running borrow cost
            if self.final_date and self.borrow_rate > 0:
                d1 = pd.to_datetime(op["entry_date"])
                d2 = pd.to_datetime(self.final_date)
                days = (d2 - d1).total_seconds() / 86400
                borrow = op["entry_price"] * op["shares"] * self.borrow_rate * (days / 365)
                gross -= borrow
            return gross


# =========================================================================
# DATA FETCHING
# =========================================================================

def fetch_data(ticker: str, days_back: int, interval: str) -> pd.DataFrame:
    """Fetch OHLC data from Yahoo Finance.

    days_back is the number of BARS we want, not calendar days.
    The function calculates an appropriate calendar-day lookback based on interval.
    """
    end = datetime.now()

    # Approximate trading bars per calendar day for each interval
    bars_per_day = {
        "1d": 1 / 1.45,   # ~252 trading days per 365 calendar days
        "1h":  7,         # ~7 trading hours per day for US stocks
        "30m": 14,
        "15m": 28,
        "5m":  84,
        "2m":  210,
        "1m":  420,
    }

    # Yahoo's hard limits on intraday lookback (in calendar days)
    yahoo_max_lookback = {
        "1d":  None,   # unlimited
        "1h":  730,
        "30m": 60,
        "15m": 60,
        "5m":  60,
        "2m":  60,
        "1m":  7,
    }

    if interval not in bars_per_day:
        raise ValueError(f"Unsupported interval: {interval}")

    # Calendar days needed to get days_back bars (with 30% padding for weekends/holidays)
    needed_calendar_days = int(days_back / bars_per_day[interval] * 1.3) + 5
    yahoo_cap = yahoo_max_lookback[interval]

    if yahoo_cap is not None and needed_calendar_days > yahoo_cap:
        max_bars = int(yahoo_cap * bars_per_day[interval])
        print(f"⚠  Yahoo Finance limits {interval} data to ~{yahoo_cap} calendar days.")
        print(f"   You requested {days_back} bars (~{needed_calendar_days} calendar days).")
        print(f"   Maximum bars actually available: ~{max_bars}.")
        print(f"   Falling back to whatever Yahoo returns.\n")
        needed_calendar_days = yahoo_cap

    start = end - timedelta(days=needed_calendar_days)

    print(f"Fetching {ticker} data from {start.date()} to {end.date()} ({interval})...")

    df = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        interval=interval,
        progress=False,
        auto_adjust=False,
    )

    if df.empty:
        raise ValueError(f"No data returned for {ticker}. Check ticker symbol and interval.")

    # Handle yfinance multi-level columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    bars_received = len(df)

    # Trim to requested number of bars (or take all if Yahoo returned less)
    if bars_received > days_back:
        df = df.tail(days_back)
        print(f"Got {len(df)} bars from {df.index[0]} to {df.index[-1]}\n")
    else:
        print(f"⚠  Requested {days_back} bars, Yahoo returned {bars_received}.")
        print(f"   Got {len(df)} bars from {df.index[0]} to {df.index[-1]}\n")

    return df


# =========================================================================
# STRATEGY ENGINES
# =========================================================================

def _fill_long_entry(prev_close: float, bar_open: float, trigger: float, slippage: float) -> float | None:
    """Fill price for a buy-limit at `trigger`, given prior bar's close.

    A buy-limit only fires if price was ABOVE the trigger and now crosses down.
    - If prev_close > trigger and bar_open <= trigger: gap down past trigger,
      fills at bar_open (favorable).
    - If prev_close > trigger and bar_open > trigger: normal intrabar fill at trigger.
    - If prev_close <= trigger: no legitimate cross, no fill (returns None).
    Slippage is added (you pay slightly more than ideal).
    """
    if prev_close <= trigger:
        return None  # price was already at/below trigger, no cross to trade
    if bar_open <= trigger:
        return bar_open + slippage
    return trigger + slippage


def _fill_long_exit(bar_open: float, trigger: float, slippage: float) -> float:
    """Fill for selling a long at `trigger`. Already in position so any cross fires.
    - If bar opens at or above trigger, fill at open (favorable gap up).
    - Otherwise fill at trigger.
    """
    if bar_open >= trigger:
        return bar_open - slippage
    return trigger - slippage


def _fill_short_entry(prev_close: float, bar_open: float, trigger: float, slippage: float) -> float | None:
    """Fill for opening a short at `trigger`, given prior bar's close.

    A sell-limit only fires if price was BELOW the trigger and now crosses up.
    Returns None if no legitimate cross.
    """
    if prev_close >= trigger:
        return None  # price was already at/above trigger
    if bar_open >= trigger:
        return bar_open - slippage
    return trigger - slippage


def _fill_short_exit(bar_open: float, trigger: float, slippage: float) -> float:
    """Fill for covering a short at `trigger`. Already in position so any cross fires."""
    if bar_open <= trigger:
        return bar_open + slippage
    return trigger + slippage


def _format_timestamp(ts, is_intraday: bool) -> str:
    """Format a timestamp - include hour/minute for intraday, just date for daily."""
    if is_intraday:
        return str(ts)[:16]  # e.g. "2026-04-07 14:30"
    return str(ts)[:10]      # e.g. "2026-04-07"


def _is_intraday(df: pd.DataFrame) -> bool:
    """Detect if the DataFrame contains intraday data based on time deltas."""
    if len(df) < 2:
        return False
    delta = df.index[1] - df.index[0]
    return delta.total_seconds() < 24 * 3600


def run_long_only(df: pd.DataFrame, low: float, high: float, shares: int, slippage: float = 0.0) -> StrategyResult:
    """Long only: buy at low, sell at high."""
    result = StrategyResult(name="LONG ONLY")
    intraday = _is_intraday(df)
    position = None  # None or "LONG"
    entry_price = 0.0
    entry_date = ""
    prev_close = None

    for date, row in df.iterrows():
        o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]
        date_str = _format_timestamp(date, intraday)

        if position is None:
            if l <= low and prev_close is not None:
                fill = _fill_long_entry(prev_close, o, low, slippage)
                if fill is not None:
                    position = "LONG"
                    entry_price = fill
                    entry_date = date_str
        elif position == "LONG":
            if h >= high:
                exit_price = _fill_long_exit(o, high, slippage)
                result.trades.append(Trade("LONG", entry_date, entry_price, date_str, exit_price, shares))
                position = None
        prev_close = c

    if position == "LONG":
        result.open_position = {
            "direction": "LONG",
            "entry_price": entry_price,
            "entry_date": entry_date,
            "shares": shares,
        }
    result.final_price = float(df.iloc[-1]["Close"])
    result.final_date = _format_timestamp(df.index[-1], _is_intraday(df))
    return result


def run_short_only(df: pd.DataFrame, low: float, high: float, shares: int,
                   slippage: float = 0.0, borrow_rate: float = 0.0) -> StrategyResult:
    """Short only: short at high, cover at low.

    borrow_rate is annualized (e.g. 0.08 = 8%/year). Borrow cost is computed as:
        entry_price * shares * borrow_rate * (calendar_days_held / 365)
    """
    result = StrategyResult(name="SHORT ONLY")
    intraday = _is_intraday(df)
    position = None
    entry_price = 0.0
    entry_date = ""
    prev_close = None

    for date, row in df.iterrows():
        o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]
        date_str = _format_timestamp(date, intraday)

        if position is None:
            if h >= high and prev_close is not None:
                fill = _fill_short_entry(prev_close, o, high, slippage)
                if fill is not None:
                    position = "SHORT"
                    entry_price = fill
                    entry_date = date_str
        elif position == "SHORT":
            if l <= low:
                exit_price = _fill_short_exit(o, low, slippage)
                trade = Trade("SHORT", entry_date, entry_price, date_str, exit_price, shares)
                trade.borrow_cost = entry_price * shares * borrow_rate * (trade.hold_calendar_days / 365)
                result.trades.append(trade)
                position = None
        prev_close = c

    if position == "SHORT":
        result.open_position = {
            "direction": "SHORT",
            "entry_price": entry_price,
            "entry_date": entry_date,
            "shares": shares,
        }
    result.final_price = float(df.iloc[-1]["Close"])
    result.final_date = _format_timestamp(df.index[-1], _is_intraday(df))
    result.borrow_rate = borrow_rate
    return result


def run_combined(df: pd.DataFrame, low: float, high: float, shares: int,
                 slippage: float = 0.0, borrow_rate: float = 0.0) -> StrategyResult:
    """Combined: alternates between long and short, flipping at each trigger."""
    result = StrategyResult(name="COMBINED (Long + Short)")
    intraday = _is_intraday(df)
    position = None
    entry_price = 0.0
    entry_date = ""
    prev_close = None

    def close_short(exit_date_str: str, exit_price: float):
        trade = Trade("SHORT", entry_date, entry_price, exit_date_str, exit_price, shares)
        trade.borrow_cost = entry_price * shares * borrow_rate * (trade.hold_calendar_days / 365)
        result.trades.append(trade)

    for date, row in df.iterrows():
        o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]
        date_str = _format_timestamp(date, intraday)

        # Both triggers might fire intraday: figure out which came first.
        hit_low = l <= low
        hit_high = h >= high

        if position is None:
            # Initial entry requires a legitimate trigger crossing
            if prev_close is not None:
                if hit_low and hit_high:
                    dist_to_high = abs(o - high)
                    dist_to_low = abs(o - low)
                    if dist_to_high < dist_to_low:
                        fill = _fill_short_entry(prev_close, o, high, slippage)
                        if fill is not None:
                            position = "SHORT"; entry_price = fill; entry_date = date_str
                    else:
                        fill = _fill_long_entry(prev_close, o, low, slippage)
                        if fill is not None:
                            position = "LONG"; entry_price = fill; entry_date = date_str
                elif hit_low:
                    fill = _fill_long_entry(prev_close, o, low, slippage)
                    if fill is not None:
                        position = "LONG"; entry_price = fill; entry_date = date_str
                elif hit_high:
                    fill = _fill_short_entry(prev_close, o, high, slippage)
                    if fill is not None:
                        position = "SHORT"; entry_price = fill; entry_date = date_str

        elif position == "LONG":
            if hit_high:
                exit_price = _fill_long_exit(o, high, slippage)
                result.trades.append(Trade("LONG", entry_date, entry_price, date_str, exit_price, shares))
                # Flip to SHORT at the same fill price.
                position = "SHORT"
                entry_price = exit_price
                entry_date = date_str

        elif position == "SHORT":
            if hit_low:
                exit_price = _fill_short_exit(o, low, slippage)
                close_short(date_str, exit_price)
                # Flip to LONG.
                position = "LONG"
                entry_price = exit_price
                entry_date = date_str

        prev_close = c

    if position is not None:
        result.open_position = {
            "direction": position,
            "entry_price": entry_price,
            "entry_date": entry_date,
            "shares": shares,
        }
    result.final_price = float(df.iloc[-1]["Close"])
    result.final_date = _format_timestamp(df.index[-1], _is_intraday(df))
    result.borrow_rate = borrow_rate
    return result


# =========================================================================
# REPORTING
# =========================================================================

def print_strategy(result: StrategyResult, capital: float):
    """Print a strategy's trades and performance."""
    print("=" * 75)
    print(f"STRATEGY: {result.name}")
    print("=" * 75)

    if not result.trades and not result.open_position:
        print("No trades triggered. Price never crossed your thresholds.")
        return

    if result.trades:
        print(f"{'#':>3} {'Direction':<7} {'Entry':<28} {'Exit':<28} {'Hold':<7} {'P&L':>10}")
        print("-" * 87)
        for i, t in enumerate(result.trades, 1):
            entry = f"{t.entry_date} @ ${t.entry_price:.2f}"
            exit_ = f"{t.exit_date} @ ${t.exit_price:.2f}"
            print(f"{i:>3} {t.direction:<7} {entry:<28} {exit_:<28} {t.hold_duration:<7} ${t.pnl:>+9.2f}")

    if result.open_position:
        op = result.open_position
        unrealized = result.unrealized_pnl
        print(f"\n  OPEN POSITION: {op['direction']} from {op['entry_date']} @ ${op['entry_price']:.2f}")
        print(f"  Current price: ${result.final_price:.2f}  ({unrealized:+.2f} unrealized)")

    total = result.realized_pnl + result.unrealized_pnl
    print(f"\n  Realized P&L:   ${result.realized_pnl:>+9.2f}")
    print(f"  Unrealized P&L: ${result.unrealized_pnl:>+9.2f}")
    print(f"  Total P&L:      ${total:>+9.2f}  ({total/capital*100:+.1f}% on ${capital:,.0f})")
    print()


def print_raw_data(df: pd.DataFrame, low: float, high: float):
    """Print every bar with markers showing which trigger levels were touched."""
    intraday = _is_intraday(df)
    print("=" * 87)
    print("RAW DATA (every bar)")
    print("=" * 87)
    print(f"{'Timestamp':<20} {'Open':>8} {'High':>8} {'Low':>8} {'Close':>8}  {'Triggers'}")
    print("-" * 87)
    for date, row in df.iterrows():
        ts = _format_timestamp(date, intraday)
        o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]
        markers = []
        if l <= low:
            markers.append(f"↓ HIT LOW (${low:.2f})")
        if h >= high:
            markers.append(f"↑ HIT HIGH (${high:.2f})")
        marker_str = "  ".join(markers) if markers else ""
        print(f"{ts:<20} {o:>8.2f} {h:>8.2f} {l:>8.2f} {c:>8.2f}  {marker_str}")
    print()


def print_market_context(df: pd.DataFrame, low: float, high: float):
    """Print summary stats about the price range."""
    print("=" * 75)
    print("MARKET CONTEXT")
    print("=" * 75)
    period_start = float(df.iloc[0]["Close"])
    period_end = float(df.iloc[-1]["Close"])
    period_high = float(df["High"].max())
    period_low = float(df["Low"].min())
    period_return = (period_end / period_start - 1) * 100

    print(f"  Period start:   ${period_start:.2f} on {str(df.index[0])[:10]}")
    print(f"  Period end:     ${period_end:.2f} on {str(df.index[-1])[:10]}")
    print(f"  Buy & hold:     {period_return:+.2f}%")
    print(f"  Period high:    ${period_high:.2f}")
    print(f"  Period low:     ${period_low:.2f}")
    print(f"  Trigger range:  ${low:.2f} - ${high:.2f}  (spread: ${high-low:.2f})")

    # How many bars touched each trigger?
    bars_below_low = (df["Low"] <= low).sum()
    bars_above_high = (df["High"] >= high).sum()
    print(f"  Bars touching low (${low:.2f}):  {bars_below_low}")
    print(f"  Bars touching high (${high:.2f}): {bars_above_high}")
    print()


# =========================================================================
# MAIN ENTRY POINT
# =========================================================================

def backtest(
    ticker: str,
    low_price: float,
    high_price: float,
    days_back: int,
    interval: str,
    shares: int,
    slippage: float = 0.0,
    borrow_rate: float = 0.0,
    print_data: bool = False,
):
    """Run all three strategies on the given ticker."""
    if low_price >= high_price:
        raise ValueError("low_price must be less than high_price")

    print()
    print(f"╔{'═' * 73}╗")
    print(f"║  MEAN-REVERSION BACKTEST: {ticker:<46}║")
    print(f"║  Buy ${low_price:.2f} / Sell ${high_price:.2f} | Last {days_back} {interval} bars | {shares} shares/trade {'':<8}║")
    if slippage > 0 or borrow_rate > 0:
        msg = f"Slippage: ${slippage:.3f}/share  |  Borrow rate: {borrow_rate*100:.1f}%/yr"
        print(f"║  {msg:<71}║")
    print(f"╚{'═' * 73}╝\n")

    # Fetch data
    df = fetch_data(ticker, days_back, interval)
    capital = low_price * shares  # capital required to enter a long position

    # Show market context
    print_market_context(df, low_price, high_price)

    # Optionally dump every bar
    if print_data:
        print_raw_data(df, low_price, high_price)

    # Run all three strategies
    long_result = run_long_only(df, low_price, high_price, shares, slippage)
    short_result = run_short_only(df, low_price, high_price, shares, slippage, borrow_rate)
    combined_result = run_combined(df, low_price, high_price, shares, slippage, borrow_rate)

    print_strategy(long_result, capital)
    print_strategy(short_result, capital)
    print_strategy(combined_result, capital)

    # Summary table
    print("=" * 75)
    print("SUMMARY")
    print("=" * 75)
    print(f"  Capital base: ${capital:,.0f} (= {shares} shares × ${low_price:.2f})\n")
    print(f"  {'Strategy':<25} {'Trades':>7} {'Realized':>12} {'+ Unrealized':>14} {'Return':>9}")
    print(f"  {'-' * 25} {'-' * 7} {'-' * 12} {'-' * 14} {'-' * 9}")
    for r in (long_result, short_result, combined_result):
        total = r.realized_pnl + r.unrealized_pnl
        ret = total / capital * 100
        print(f"  {r.name:<25} {len(r.trades):>7} ${r.realized_pnl:>+10.2f} ${total:>+12.2f} {ret:>+7.1f}%")
    print()
    print("⚠  Real-world frictions:")
    print(f"   - Slippage modeled: ${slippage:.3f}/share" + (" (set to 0)" if slippage == 0 else ""))
    print(f"   - Short borrow modeled: {borrow_rate*100:.1f}%/yr" + (" (set to 0)" if borrow_rate == 0 else ""))
    print("   - Gap fills modeled: limit orders fill at favorable open price when price gaps past trigger")
    print("   - Entry triggers require legitimate price crossing (no first-bar lookahead)")
    print("   - NOT modeled: capital gains tax (DK: 27% to 63,300 DKK then 42%)")
    print("   - NOT modeled: whether your broker even allows shorting individual US stocks")
    print()

    return {
        "long": long_result,
        "short": short_result,
        "combined": combined_result,
        "data": df,
    }


if __name__ == "__main__":
    # =====================================================================
    # EDIT THESE VALUES TO TEST DIFFERENT SCENARIOS
    # =====================================================================
    backtest(
        ticker="CRSP",       # any Yahoo Finance ticker symbol
        low_price=50.0,      # buy long here / cover short here
        high_price=55.0,     # sell long here / open short here
        days_back=150,        # number of bars to analyze
        interval="1d",       # "1d", "1h", "30m", "15m", "5m"
        shares=100,          # shares per trade
        slippage=0.02,       # $/share lost to bid-ask spread (0.0 to disable)
        borrow_rate=0.08,    # annualized short borrow cost (e.g. 0.08 = 8%/year)
        print_data=True,     # set True to dump every bar with trigger markers
    )