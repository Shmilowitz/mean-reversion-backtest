import pandas as pd

def check_signal_performance():
    file_path = "sp500_stocks.csv"
    if not os.path.exists(file_path):
        print("CSV file not found.")
        return

    # Load the data
    df = pd.read_csv(file_path, parse_dates=['date'])
    
    # These are the signals you posted earlier (Entry on May 6th)
    my_signals = [
        {'ticker': 'DD',   'type': 'SHORT', 'entry_price': 50.07},
        {'ticker': 'DOC',  'type': 'SHORT', 'entry_price': 19.50},
        {'ticker': 'DVA',  'type': 'SHORT', 'entry_price': 193.88},
        {'ticker': 'EA',   'type': 'LONG',  'entry_price': 200.79},
        {'ticker': 'IFF',  'type': 'SHORT', 'entry_price': 82.93},
        {'ticker': 'JKHY', 'type': 'LONG',  'entry_price': 142.88}
    ]

    latest_date = df['date'].max()
    print(f"--- PERFORMANCE CHECK: ENTRY (May 6) vs. CURRENT ({latest_date.date()}) ---")
    
    results = []
    for sig in my_signals:
        ticker_data = df[df['symbol'] == sig['ticker']].sort_values('date')
        
        if ticker_data.empty:
            continue
            
        current_price = ticker_data.iloc[-1]['close']
        
        # Calculate PnL (Profit and Loss)
        if sig['type'] == 'LONG':
            pnl = ((current_price - sig['entry_price']) / sig['entry_price']) * 100
        else: # SHORT
            pnl = ((sig['entry_price'] - current_price) / sig['entry_price']) * 100
            
        results.append({
            'Ticker': sig['ticker'],
            'Direction': sig['type'],
            'Entry': sig['entry_price'],
            'Current': round(current_price, 2),
            'PnL %': f"{round(pnl, 2)}%",
            'Outcome': "🟢 PROFIT" if pnl > 0 else ("🔴 LOSS" if pnl < 0 else "⚪ NO CHANGE")
        })

    # Display results
    perf_df = pd.DataFrame(results)
    print("=" * 80)
    print(perf_df.to_string(index=False))
    print("=" * 80)
    
    if latest_date.date() == pd.to_datetime('2026-05-06').date():
        print("\nNOTE: Your CSV data still ends on May 6. To see movement, you need to update the file with May 7/8 data!")

if __name__ == "__main__":
    import os
    check_signal_performance()