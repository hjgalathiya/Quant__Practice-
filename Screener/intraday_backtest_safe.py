# intraday_backtest_safe.py
import os
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import time, datetime

# ---------- CONFIG ----------
TICKER_FILE = "fno_list.txt"
RESULTS_CSV = "intraday_backtest_results.csv"

INTERVAL = "5m"           # '5m' or '1m' (if available)
LOOKBACK_PERIOD = "1d"   # yfinance period string
MARKET_OPEN = time(9, 15)
MARKET_CLOSE = time(15, 30)

TARGET_PCT = 0.020 # 1%
STOP_PCT = 0.020 #0.5%
# ----------------------------

# --- safe helpers ---
def to_scalar(x):
    """Return a Python scalar (float/int/None) from pandas scalar-like values."""
    if x is None:
        return None
    # if it's already a plain python scalar
    if isinstance(x, (int, float, str, bool)):
        return x
    # if it's a numpy scalar
    try:
        return x.item()
    except Exception:
        pass
    # fallback: if it's a Series/NDArray, try iloc[0]
    try:
        return x.iloc[0]
    except Exception:
        pass
    try:
        return list(x)[0]
    except Exception:
        return None

# ---------- IO helpers ----------
def load_tickers(path=TICKER_FILE):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Create it with one ticker per line (e.g. RELIANCE.NS).")
    with open(path, "r", encoding="utf-8") as f:
        tickers = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    return tickers

def fetch_intraday(ticker, period=LOOKBACK_PERIOD, interval=INTERVAL):
    """Download intraday data and convert index to naive Asia/Kolkata datetimes."""
    try:
        df = yf.download(ticker, period=period, interval=interval, progress=False)
    except Exception as e:
        print(f"Error downloading {ticker}: {e}")
        return pd.DataFrame()

    if df.empty:
        return df

    # ensure datetime index
    df.index = pd.to_datetime(df.index)

    # make timezone handling robust: convert to Asia/Kolkata then drop tz
    try:
        # if tz-aware already
        if df.index.tz is not None:
            df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
        else:
            # assume UTC then convert
            df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata").tz_localize(None)
    except Exception:
        # last resort: leave as-is (naive)
        pass

    # keep only regular market session rows (09:15 to 15:30)
    try:
        df = df.between_time(MARKET_OPEN, MARKET_CLOSE)
    except Exception:
        # if index not time-like for some reason, return as-is
        pass

    return df

# --- improved first 15-min function ---
def first_15min_candle_for_date(df_date):
    """Compute first 15-min candle between 09:15(incl) and 09:30(excl). Returns dict or None."""
    mask = (df_date.index.time >= MARKET_OPEN) & (df_date.index.time < time(9, 30))
    first15 = df_date.loc[mask]
    if first15.empty:
        return None

    o = to_scalar(first15['Open'].iloc[0])
    h = to_scalar(first15['High'].max())
    l = to_scalar(first15['Low'].min())
    c = to_scalar(first15['Close'].iloc[-1])
    vol = to_scalar(first15['Volume'].sum())

    # convert to python numeric types
    try:
        o = float(o)
        h = float(h)
        l = float(l)
        c = float(c)
        vol = int(vol)
    except Exception:
        return None

    return {"Open": o, "High": h, "Low": l, "Close": c, "Volume": vol}

# --- backtest logic for one ticker ---
def backtest_one_ticker(ticker):
    df = fetch_intraday(ticker)
    if df.empty:
        print(f"{ticker}: no intraday data returned.")
        return []

    results = []
    df = df.copy()
    df['date'] = df.index.date
    grouped = df.groupby('date')

    for date, group in grouped:
        # need at least some candles after 09:30 to look for triggers
        if group.shape[0] < 2:
            continue

        first15 = first_15min_candle_for_date(group)
        if not first15:
            continue

        first15_high = float(first15['High'])
        # rows at or after 09:30 (09:30 included as first post-15m candle)
        mask_after = group.index.time >= time(9, 30)
        later = group.loc[mask_after]

        # Find first candle that closes above first15_high
        trigger_idx = None
        entry_price = None

        for idx, row in later.iterrows():
            close_val = row.get('Close', None)
            close_val = to_scalar(close_val)

            # skip if close is NaN / not convertible
            if close_val is None:
                continue
            try:
                close_f = float(close_val)
            except Exception:
                continue

            if close_f > first15_high:
                trigger_idx = idx
                entry_price = close_f
                break

        if trigger_idx is None:
            continue  # no trigger this day

        # target & stop
        target_price = entry_price * (1 + TARGET_PCT)
        stop_price = entry_price * (1 - STOP_PCT)

        # scan subsequent candles to see which hits first
        subsequent = later.loc[later.index > trigger_idx]
        outcome = None
        exit_time = None
        exit_price = None

        for idx2, r2 in subsequent.iterrows():
            high_val = to_scalar(r2.get('High', None))
            low_val = to_scalar(r2.get('Low', None))

            # skip if missing
            if high_val is None or low_val is None:
                continue

            try:
                high = float(high_val)
                low = float(low_val)
            except Exception:
                continue

            # conservative tie-break: if both touched same candle -> assume stop first
            if low <= stop_price and high >= target_price:
                outcome = "LOSS"
                exit_time = idx2
                exit_price = stop_price
                break
            if high >= target_price:
                outcome = "WIN"
                exit_time = idx2
                exit_price = target_price
                break
            if low <= stop_price:
                outcome = "LOSS"
                exit_time = idx2
                exit_price = stop_price
                break

        # if no hit, exit at day's last available price (or last subsequent candle)
        if outcome is None:
            last_row = subsequent.iloc[-1] if not subsequent.empty else group.iloc[-1]
            exit_time = last_row.name
            exit_price = float(to_scalar(last_row['Close']))
            outcome = "NO_HIT"
            pnl_pct = (exit_price - entry_price) / entry_price * 100
        else:
            pnl_pct = (exit_price - entry_price) / entry_price * 100

        results.append({
            "symbol": ticker,
            "date": str(date),
            "entry_time": str(trigger_idx),
            "entry_price": round(entry_price, 4),
            "target_price": round(target_price, 4),
            "stop_price": round(stop_price, 4),
            "exit_time": str(exit_time),
            "exit_price": round(exit_price, 4),
            "outcome": outcome,
            "pnl_pct": round(pnl_pct, 4)
        })

    return results

# --- run backtest across tickers ---
def run_backtest(tickers):
    all_trades = []
    for t in tickers:
        print(f"Backtesting {t} ...")
        trades = backtest_one_ticker(t)
        print(f"  {len(trades)} trades found for {t}")
        all_trades.extend(trades)

    if not all_trades:
        print("No trades found across tickers/dates.")
        return None

    df = pd.DataFrame(all_trades)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"Saved results to {RESULTS_CSV}")

    # summary
    wins = df[df['outcome'] == "WIN"].shape[0]
    losses = df[df['outcome'] == "LOSS"].shape[0]
    nohits = df[df['outcome'] == "NO_HIT"].shape[0]
    total = df.shape[0]
    avg_pnl = df['pnl_pct'].mean()

    print("\n=== Summary ===")
    print(f"Total trades: {total}")
    print(f"Wins: {wins}, Losses: {losses}, No-hit (day exit): {nohits}")
    print(f"Win rate: {wins/total*100:.2f}%")
    print(f"Avg P&L % per trade: {avg_pnl:.3f}%")
    return df

# ---------- main ----------
if __name__ == "__main__":
    try:
        tickers = load_tickers()
    except Exception as e:
        print("Error loading tickers:", e)
        raise SystemExit(1)

    start = datetime.now()
    print(f"Starting backtest for {len(tickers)} tickers at {start.isoformat()}")
    run_backtest(tickers)
    print("Done. Elapsed:", datetime.now() - start)
