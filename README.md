# Multi-Factor Equity Backtest — Python

Project: reproducible multi-factor equity backtest (momentum-based demo).
Files:
- `backtest/engine.py` — minimal monthly-rebalance engine (downloads prices if missing).
- `backtest/data.py` — data downloader with retry and threads=False.
- `reports/` — figures, CSVs, and research notes.

How to run:
1. source .venv/bin/activate
2. pip install -r requirements.txt
3. python backtest/engine.py