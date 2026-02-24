# backtest/engine.py
import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# try to import local helpers if present
try:
    from .data import download_prices
    from .metrics import cagr, annual_vol, sharpe, max_drawdown
except Exception:
    # fallback simple implementations if metrics not present
    def download_prices(tickers, start="2010-01-01"):
        import yfinance as yf
        data = yf.download(tickers, start=start, auto_adjust=True)["Close"]
        return data.dropna(how="all")

    def cagr(daily_returns):
        cumulative = (1 + daily_returns).prod()
        years = len(daily_returns) / 252
        return cumulative ** (1 / years) - 1

    def annual_vol(daily_returns):
        return daily_returns.std() * np.sqrt(252)

    def sharpe(daily_returns, rf=0.0):
        return (cagr(daily_returns) - rf) / annual_vol(daily_returns)

    def max_drawdown(daily_returns):
        cum = (1 + daily_returns).cumprod()
        peak = cum.cummax()
        drawdown = (cum - peak) / peak
        return drawdown.min()


def resample_month_ends(dates):
    # given DatetimeIndex, return month-end indices present in prices
    months = dates.to_period("M")
    last_of_month = dates[months != months.shift(-1)]
    return last_of_month


def compute_momentum(prices, lookback_days=252, exclude_days=21):
    # lookback in trading days; momentum = total return over lookback minus recent exclude_days
    total = prices.pct_change(periods=lookback_days)
    short = prices.pct_change(periods=exclude_days)
    mom = total - short
    return mom


def make_targets(momentum, top_q=0.3, bottom_q=0.3):
    # rank at each date and assign +1 to top_q, -1 to bottom_q, 0 otherwise
    ranks = momentum.rank(axis=1, method="first", pct=True)
    long_mask = ranks >= (1 - top_q)
    short_mask = ranks <= bottom_q
    targets = pd.DataFrame(0.0, index=momentum.index, columns=momentum.columns)
    targets[long_mask] = 1.0
    targets[short_mask] = -1.0
    # normalize so longs sum to +1 and shorts sum to -1 (equal-dollar within side)
    def normalize_row(row):
        longs = (row > 0)
        shorts = (row < 0)
        if longs.any():
            row[longs] = row[longs] / row[longs].sum()
        if shorts.any():
            row[shorts] = row[shorts] / -row[shorts].sum()  # negatives sum to -1
        return row

    targets = targets.apply(normalize_row, axis=1)
    return targets


def run_backtest(prices, rebalance_freq="M", lookback_days=252, exclude_days=21,
                 top_q=0.3, bottom_q=0.3, transaction_cost=0.0005):
    prices = prices.sort_index().ffill().dropna(axis=1, how="all")
    daily_ret = prices.pct_change().fillna(0)

    momentum = compute_momentum(prices, lookback_days=lookback_days, exclude_days=exclude_days)
    # select rebalance dates
    rebalance_dates = resample_month_ends(prices.index)

    targets = make_targets(momentum, top_q=top_q, bottom_q=bottom_q)
    # carry forward most recent target between rebalance dates (only keep targets on rebalance days)
    # we will compute weights on rebalance days only
    weight = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)

    last_weights = pd.Series(0.0, index=prices.columns)
    for d in prices.index:
        if d in rebalance_dates and d in targets.index:
            new_w = targets.loc[d].fillna(0.0)
            # compute turnover to charge transaction cost on trades (sum of abs(weight change))
            turnover = (new_w - last_weights).abs().sum()
            last_weights = new_w
        weight.loc[d] = last_weights

    # portfolio daily returns = sum(weight * daily_ret) - transaction_cost * daily_turnover_on_rebalance
    # compute turnover series: only non-zero on rebalance days
    turnover_series = pd.Series(0.0, index=prices.index)
    last_w = pd.Series(0.0, index=prices.columns)
    for d in rebalance_dates:
        if d in targets.index and d in prices.index:
            new_w = targets.loc[d].fillna(0.0)
            turnover_series.loc[d] = (new_w - last_w).abs().sum()
            last_w = new_w

    port_ret = (weight.shift(1).fillna(0) * daily_ret).sum(axis=1)  # apply previous day's weights
    cost = turnover_series * transaction_cost
    # cost occurs on rebalance day returns (we subtract cost on that day's return)
    port_ret = port_ret.sub(cost, fill_value=0.0)
    port_ret = port_ret.fillna(0.0)

    # compute metrics
    metrics = {
        "CAGR": cagr(port_ret + 0.0),
        "Annual Vol": annual_vol(port_ret + 0.0),
        "Sharpe": sharpe(port_ret + 0.0),
        "Max Drawdown": max_drawdown(port_ret + 0.0),
    }

    return port_ret, metrics


def main():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)
    prices_path = data_dir / "prices.csv"

    if prices_path.exists():
        prices = pd.read_csv(prices_path, index_col=0, parse_dates=True)
    else:
        # small example universe (replace with your tickers file later)
        tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META", "TSLA", "NVDA", "JPM", "V", "MA"]
        prices = download_prices(tickers, start="2012-01-01")
        prices.to_csv(prices_path)

    port_ret, metrics = run_backtest(prices)

    print("Backtest metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    cum = (1 + port_ret).cumprod()
    figdir = root / "reports" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    plt.plot(cum.index, cum.values, lw=2)
    plt.title("Portfolio Cumulative Returns")
    plt.ylabel("Cumulative Return")
    plt.grid(True)
    out = figdir / "cumulative_returns.png"
    plt.savefig(out, bbox_inches="tight", dpi=150)
    print("Saved figure ->", out)

    # save daily returns to csv for inspection
    (root / "reports").mkdir(exist_ok=True)
    (root / "reports" / "daily_returns.csv").write_text(port_ret.to_csv())

if __name__ == "__main__":
    main()