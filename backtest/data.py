# backtest/data.py (robust download)
import time
import yfinance as yf
import pandas as pd

def download_prices(tickers, start='2010-01-01', retry=3, pause=1.0):
    # threads=False avoids sqlite lock issues inside yfinance cache
    attempt = 0
    while attempt < retry:
        try:
            data = yf.download(tickers, start=start, auto_adjust=True, threads=False)
            # if single ticker, yf.download may return Series; coerce to DataFrame
            if isinstance(data, pd.Series):
                data = data.to_frame()
            # get close prices whichever shape
            if 'Close' in data.columns:
                close = data['Close']
            else:
                # when group_by='ticker' not present, data is DataFrame with tickers as columns
                close = data
            close = close.dropna(how='all').sort_index()
            return close
        except Exception as e:
            attempt += 1
            print(f"download attempt {attempt} failed: {e!r}; retrying in {pause} sec")
            time.sleep(pause)
    # final attempt (let exception propagate)
    return yf.download(tickers, start=start, auto_adjust=True, threads=False)