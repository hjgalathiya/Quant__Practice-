# weekly_breakout_screener.py
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import os

FNO_FILE = "fno_list.txt"
OUTPUT_CSV = "weekly_breakout_signals.csv"
LOOKBACK_DAYS = 90  # enough history to include multiple weeks

def load_tickers(path=FNO_FILE):
    if os.path.exists(path):
        with open(path, "r") as f:
            tickers = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        return tickers
    # fallback - small default set
    return ["RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS"]

def fetch_daily_df(ticker, period=f"{LOOKBACK_DAYS}d"):
    try:
        df = yf.download(ticker, period=period, interval="1d", progress=False)
        if df.empty:
            return None
        # remove timezone to make comparisons simple
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df
    except Exception as e:
        print(f"Error fetching {ticker}: {e}")
        return None

def previous_week_high_and_last_close(df):
    """
    Returns: (prev_week_high, last_close, last_date) or (None, None, None) if not available.
    Logic:
      - define weeks using Period with freq='W-FRI' (weeks end on Friday)
      - try to get the week immediately before current calendar week (preferred)
      - if that week not present in data, fallback to the most recent completed week in the df
    """
    if df is None or df.empty:
        return (None, None, None)

    # annotate week periods (weeks ending on Friday)
    df = df.copy()
    df['week'] = df.index.to_period('W-FRI')

    # prefer the calendar previous week relative to today
    today_period = pd.Timestamp.now().to_period('W-FRI')
    wanted_prev = today_period - 1

    weeks_present = sorted(df['week'].unique())

    # if wanted_prev exists in our fetched data, use it
    if wanted_prev in df['week'].values:
        prev_period = wanted_prev
    else:
        # fallback: use the latest completed week available in df which is strictly < last observed day week
        last_data_period = df['week'].iloc[-1]
        # If last_data_period < today_period then last_data_period is a completed week - use it
        # Otherwise use second last period if it exists
        if last_data_period < today_period:
            prev_period = last_data_period
        else:
            # we'll attempt to use the period before the last observed
            idx = weeks_present.index(last_data_period)
            if idx >= 1:
                prev_period = weeks_present[idx-1]
            else:
                return (None, None, None)

    prev_week_mask = df['week'] == prev_period
    prev_week_df = df.loc[prev_week_mask]

    if prev_week_df.empty:
        return (None, None, None)

    prev_high = prev_week_df['High'].max()
    last_date = df.index.max().date()
    last_close = df['Close'].iloc[-1]

    return (float(prev_high), float(last_close), last_date)

def run_screener(tickers):
    results = []
    for t in tickers:
        df = fetch_daily_df(t)
        if df is None or df.shape[0] < 5:
            print(f"{t}: insufficient data.")
            continue

        prev_high, last_close, last_date = previous_week_high_and_last_close(df)
        if prev_high is None:
            print(f"{t}: could not determine previous week high.")
            continue

        signal = "BUY" if last_close > prev_high else ""
        pct_above = (last_close - prev_high) / prev_high * 100 if prev_high else None

        row = {
            "timestamp": datetime.now().isoformat(),
            "symbol": t,
            "last_date": str(last_date),
            "last_close": last_close,
            "prev_week_high": prev_high,
            "pct_above": round(pct_above, 2) if pct_above is not None else None,
            "signal": signal
        }
        results.append(row)

        # console friendly
        if signal:
            print(f"✅ {t} | {last_date} close {last_close:.2f} > prev week high {prev_high:.2f} -> SIGNAL {signal}")
        else:
            print(f"   {t} | {last_date} close {last_close:.2f} <= prev week high {prev_high:.2f}")

    # save results to CSV (append if exists)
    dfout = pd.DataFrame(results)
    if dfout.empty:
        print("No results to write.")
        return dfout

    if not os.path.exists(OUTPUT_CSV):
        dfout.to_csv(OUTPUT_CSV, index=False)
    else:
        # append without duplicating header
        dfout.to_csv(OUTPUT_CSV, mode='a', index=False, header=False)
    print(f"\nSaved {len(dfout)} rows to {OUTPUT_CSV}")
    return dfout

if __name__ == "__main__":
    tickers = load_tickers()
    print(f"Loaded {len(tickers)} tickers.")
    run_screener(tickers)
