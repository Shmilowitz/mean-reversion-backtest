import yfinance as yf
import pandas as pd
import numpy as np
from dataclasses import dataclass

@dataclass
class Trade:
    direction: str
    entry_date: str
    entry_price: float
    exit_date: str
    exit_price: float
    shares: int
    exit_reason: str = "Target"
    commission: float = 5.0      
    borrow_rate: float = 0.08    

    @property
    def hold_days(self) -> float:
        return max((pd.to_datetime(self.exit_date) - pd.to_datetime(self.entry_date)).days, 1)

    @property
    def borrow_cost(self) -> float:
        if self.direction == "SHORT":
            return (self.entry_price * self.shares) * self.borrow_rate * (self.hold_days / 365)
        return 0.0

    @property
    def total_costs(self) -> float:
        return (self.commission * 2) + self.borrow_cost

    @property
    def net_pnl(self) -> float:
        gross = (self.exit_price - self.entry_price) * self.shares if self.direction == "LONG" else (self.entry_price - self.exit_price) * self.shares
        return gross - self.total_costs

    @property
    def entry_value(self) -> float: return self.entry_price * self.shares
    @property
    def exit_value(self) -> float: return self.exit_price * self.shares

class StrategyResult:
    def __init__(self, name):
        self.name = name
        self.trades = []

    def calculate_metrics(self, cap):
        if len(self.trades) < 2: return {"sharpe": 0.0, "mdd": 0.0, "win_rate": 0.0}
        pnls = [t.net_pnl for t in self.trades]
        equity = np.cumsum(pnls) + cap
        mdd = ((equity - np.maximum.accumulate(equity)) / np.maximum.accumulate(equity)).min() * 100
        rets = pd.Series(pnls) / cap
        sharpe = (rets.mean() / rets.std()) * np.sqrt(252) if rets.std() != 0 else 0
        wins = len([t for t in self.trades if t.net_pnl > 0])
        return {"sharpe": round(sharpe, 2), "mdd": round(mdd, 1), "win_rate": round(wins/len(self.trades)*100, 1)}

def calculate_adx(df, n=14):
    h, l, c = df['High'], df['Low'], df['Close']
    p_dm = (h.diff()).clip(lower=0)
    m_dm = (-l.diff()).clip(lower=0)
    tr = pd.concat([h-l, abs(h-c.shift()), abs(l-c.shift())], axis=1).max(axis=1)
    atr = tr.rolling(n).mean()
    p_di = 100 * (p_dm.rolling(n).mean() / (atr + 1e-9))
    m_di = 100 * (m_dm.rolling(n).mean() / (atr + 1e-9))
    dx = 100 * abs(p_di - m_di) / (p_di + m_di + 1e-9)
    return dx.rolling(n).mean()

def run_engine(df, cap, stop_pct, adx_cutoff):
    res = StrategyResult("RUN")
    pos, entry_p, entry_d, shares = None, 0.0, "", 0
    df = df.dropna(subset=['Low_T', 'High_T', 'ADX']).copy()
    if df.empty: return res
    prev_c = df.iloc[0]["Close"]

    for date, row in df.iterrows():
        dt = str(date)[:10]
        if pos:
            s_p = entry_p * (1 - stop_pct) if pos == "LONG" else entry_p * (1 + stop_pct)
            if (pos == "LONG" and row['Low'] <= s_p) or (pos == "SHORT" and row['High'] >= s_p):
                res.trades.append(Trade(pos, entry_d, entry_p, dt, s_p, shares, "STOP"))
                pos = None; continue
            if (pos == "LONG" and row['High'] >= row['High_T']):
                res.trades.append(Trade("LONG", entry_d, entry_p, dt, row['High_T'], shares, "TARGET"))
                pos = None
            elif (pos == "SHORT" and row['Low'] <= row['Low_T']):
                res.trades.append(Trade("SHORT", entry_d, entry_p, dt, row['Low_T'], shares, "TARGET"))
                pos = None

        if pos is None and row['ADX'] < adx_cutoff:
            if row['Low'] <= row['Low_T'] and prev_c > row['Low_T']:
                pos, entry_d, entry_p = "LONG", dt, row['Low_T']
                shares = int(cap / entry_p)
            elif row['High'] >= row['High_T'] and prev_c < row['High_T']:
                pos, entry_d, entry_p = "SHORT", dt, row['High_T']
                shares = int(cap / entry_p)
        prev_c = row['Close']
    return res

def start_backtest():
    tickers = ["CRSP", "EDIT", "BEAM", "NTLA", "VRTX"]
    all_results = []
    cap, adx_limit = 5000.0, 25
    sds, sts = [1.5, 2.0, 2.5], [0.05, 0.08, 0.12]

    print("\n--- RUNNING GRID SEARCH ---")
    for ticker in tickers:
        df = yf.download(ticker, period="1y", interval="1d", progress=False)
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        df['SMA'], df['STD'], df['ADX'] = df['Close'].rolling(20).mean(), df['Close'].rolling(20).std(), calculate_adx(df)

        for sd in sds:
            df['Low_T'], df['High_T'] = df['SMA'] - (df['STD'] * sd), df['SMA'] + (df['STD'] * sd)
            for st in sts:
                res = run_engine(df, cap, st, adx_limit)
                m = res.calculate_metrics(cap)
                all_results.append({"Ticker": ticker, "SD": sd, "Stop": st, "Result": res, "Metrics": m})

    summary = pd.DataFrame([{
        "ID": i, "Ticker": r['Ticker'], "SD": r['SD'], "Stop": f"{int(r['Stop']*100)}%",
        "Trades": len(r['Result'].trades), "NetPnL": round(sum(t.net_pnl for t in r['Result'].trades), 2),
        "Sharpe": r['Metrics']['sharpe'], "MaxDD": f"{r['Metrics']['mdd']}%"
    } for i, r in enumerate(all_results)])

    print("\n" + "="*85 + "\n" + summary.sort_values(by="NetPnL", ascending=False).to_string(index=False) + "\n" + "="*85)

    while True:
        choice = input("\nEnter ID for Deep Dive (or 'exit'): ")
        if choice.lower() == 'exit': break
        try:
            run = all_results[int(choice)]
            trades = run['Result'].trades
            print(f"\n=== {run['Ticker']} DEEP DIVE (SD: {run['SD']}, Stop: {run['Stop']*100}%) ===")
            print(f"{'Date':<12} | {'Side':<5} | {'Price ($)':<16} | {'Value ($)':<20} | {'Fees ($)':<8} | {'Net PnL':<9} | {'Reason'}")
            print(f"{'':<12} | {'':<5} | {'Entry' : <7} / {'Exit' : >7} | {'Entry' : <9} / {'Exit' : >9} | {'':<8} | {'':<9} |")
            print("-" * 110)
            for t in trades:
                price_str = f"{t.entry_price:>7.2f} / {t.exit_price:>7.2f}"
                value_str = f"{t.entry_value:>9.2f} / {t.exit_value:>9.2f}"
                print(f"{t.entry_date:<12} | {t.direction:<5} | {price_str:<16} | {value_str:<20} | {t.total_costs:>8.2f} | {t.net_pnl:>9.2f} | {t.exit_reason}")
            print(f"\n[CHART]: https://finance.yahoo.com/chart/{run['Ticker']}")
        except: print("Invalid ID.")

if __name__ == "__main__":
    start_backtest()