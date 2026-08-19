# Mean Reversion Backtest

Backtests a simple mean-reversion strategy (Bollinger-band style: buy near the lower band, sell near the upper band, with a short side too) across the S&P 500, then ranks tickers by Sharpe ratio and net P&L.

- **LONG** — buy at the low band, sell at the high band
- **SHORT** — short at the high band, cover at the low band
- **COMBINED** — alternates long/short as price crosses the bands

Models commission and short-borrow cost per trade so results aren't just gross P&L.

## Run

```
pip install yfinance pandas
python mean_reversion_backtest.py
```

Or import it directly:

```python
from mean_reversion_backtest import backtest
backtest(ticker="CRSP", low_price=50, high_price=55, days_back=50, interval="1d")
```

`gemini_mean_reversion_backtest.py` / `gemini_mean_reversion_backtest (2).py` are two in-progress variants exploring a `curl_cffi`-based fetch path to get around Yahoo Finance rate-limiting — not yet consolidated into the main script.

Sample output from a full 503-ticker scan is in `05_08_2026.txt`.

## Data

`dataset/` (S&P 500 daily price history from Kaggle) isn't tracked here — it's ~370MB. Grab it from [the Kaggle dataset](https://www.kaggle.com/datasets/darkmatternet/s-and-p-500-stocks-25-years-of-data-updated-daily) and unzip into `dataset/` if you need the offline data path instead of live `yfinance` pulls.
